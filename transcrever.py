# -*- coding: utf-8 -*-
"""Transcreve arquivos de audio (e o audio de videos) para agentes e para o terminal.

O ditado.py e um servico: carrega o modelo uma vez e espera o atalho. Isto aqui
e o contrario -- um processo que sobe, transcreve o que pediram e sai. Serve
para um agente (Grok Bot, Claude Code, Codex) mandar um .ogg do WhatsApp ou um
.mp4 e receber o texto, sem abrir o microfone e sem mexer no historico.

Desenho:
  1. CPU e caminho de primeira classe. Sem GPU discreta o padrao e int8 na CPU,
     com o modelo de config.py (large-v3-turbo, ja baixado para o ditado).
  2. GPU entra sozinha quando o ctranslate2 ve CUDA. O cuBLAS do
     requirements-gpu.txt, se existir no venv, entra no PATH deste processo --
     o mesmo recorte do ditado.py no repositorio de origem.
  3. Progresso vai para stderr; o resultado (texto, JSON, SRT, VTT) vai para
     stdout. Agente le stdout; humano acompanha stderr.
  4. Offline: local_files_only=True, igual ao servico. Sem o modelo no cache,
     sai com codigo 3 e a instrucao de download.
  5. Nao abre porta, nao grava em historico/, nao mata o ditado.py.

Uso:
  python transcrever.py audio.wav
  python transcrever.py pasta --json
  python transcrever.py nota.ogg --srt --saida nota.srt
"""
import os
import sys
import json
import time
import wave
import glob
import shutil
import tempfile
import argparse
import traceback
import subprocess

# GPU NVIDIA no Windows: o ctranslate2 carrega o cuBLAS em tempo de execucao e
# nao o traz na wheel. Quem instalou o requirements-gpu.txt tem o cuBLAS dentro
# do venv; a pasta dele entra no PATH deste processo, e so dele. Sem o pacote,
# a pasta nao existe e nada muda. No Linux a pasta Lib/ nao existe e o if falha
# em silencio -- o CUDA do sistema, se houver, continua valendo.
_CUBLAS = os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "cublas", "bin")
if os.path.isdir(_CUBLAS):
    os.environ["PATH"] = _CUBLAS + os.pathsep + os.environ.get("PATH", "")

RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RAIZ)
import config

# Codigos de saida que um agente pode ramificar sem ler a mensagem.
SAIDA_OK = 0
SAIDA_USO = 1
SAIDA_ARQUIVO = 2
SAIDA_MODELO = 3
SAIDA_TRANSCRICAO = 4
SAIDA_CUDA = 5

EXTENSOES = (
    ".wav", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".oga",
    ".flac", ".wma", ".mp4", ".webm", ".mkv", ".mov", ".avi",
)

# No Windows o console do agente as vezes nao e UTF-8; sem isto um acento
# no texto transcrito derruba o processo na hora de imprimir.
for _fluxo in (sys.stdout, sys.stderr):
    try:
        _fluxo.reconfigure(encoding="utf-8")
    except Exception:
        pass


def log(msg):
    """Progresso e diagnostico: sempre stderr, para stdout ficar so com o resultado."""
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def cuda_disponivel():
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def escolher_device(pedido):
    """auto: CUDA se o ctranslate2 enxergar GPU; senao CPU. cpu/cuda forcam."""
    if pedido == "cpu":
        return "cpu"
    if pedido == "cuda":
        if not cuda_disponivel():
            log("CUDA pedida, mas o ctranslate2 nao encontrou GPU.")
            sys.exit(SAIDA_CUDA)
        return "cuda"
    if cuda_disponivel():
        return "cuda"
    return "cpu"


def escolher_compute_type(device, pedido):
    if pedido:
        return pedido
    # int8 e o mais rapido medido neste repo, na Pascal e na CPU.
    if device == "cpu":
        return "int8"
    return getattr(config, "COMPUTE_TYPE", "int8")


def localizar_ffmpeg():
    """PATH primeiro; no Windows, os mesmos cantos que o gravar.ps1 ja procura."""
    for nome in ("ffmpeg", "ffmpeg.exe"):
        achado = shutil.which(nome)
        if achado:
            return achado
    locais = []
    localapp = os.environ.get("LOCALAPPDATA", "")
    if localapp:
        locais.extend([
            os.path.join(localapp, "Microsoft", "WinGet", "Links", "ffmpeg.exe"),
        ])
        padrao = os.path.join(localapp, "Microsoft", "WinGet", "Packages")
        if os.path.isdir(padrao):
            locais.extend(glob.glob(os.path.join(padrao, "**", "ffmpeg.exe"),
                                    recursive=True))
    for c in locais:
        if c and os.path.isfile(c):
            return c
    return None


def carregar_vocabulario():
    """Le vocabulario.json se existir. Sem o arquivo, segue sem glossario.

    O ditado exige o arquivo porque e o uso diario. Um agente transcrevendo um
    anexo nao deve falhar so porque a pessoa ainda nao copiou o exemplo.
    """
    caminho = os.path.join(RAIZ, "vocabulario.json")
    if not os.path.isfile(caminho):
        return None, None, (None, {})
    with open(caminho, encoding="utf-8") as f:
        v = json.load(f)
    termos = v.get("prioritarios", [])
    # Mesmo formato medido no ditado: lista curta, virgulas, ponto no fim.
    hotwords = ", ".join(termos) + "." if termos else None
    # initial_prompt: o Whisper le como texto imediatamente anterior. A bancada
    # usa isto; em arquivo longo segura melhor o vocabulario do que hotwords.
    if termos:
        initial_prompt = "Vocabulario: " + ", ".join(termos) + "."
    else:
        initial_prompt = None
    return hotwords, initial_prompt, compilar_correcoes(v.get("correcoes", {}))


def compilar_correcoes(correcoes):
    """Uma passada de regex, chaves da maior para a menor -- igual ao ditado.py."""
    import re
    uteis = {k: v for k, v in correcoes.items() if k != v}
    if not uteis:
        return None, {}
    chaves = sorted(uteis, key=len, reverse=True)
    padrao = re.compile("|".join(r"(?<!\w)" + re.escape(k) + r"(?!\w)" for k in chaves))
    return padrao, uteis


def aplicar_correcoes(texto, compiladas):
    padrao, mapa = compiladas
    if not texto or padrao is None:
        return texto
    return padrao.sub(lambda m: mapa[m.group(0)], texto)


def e_audio(caminho):
    return os.path.splitext(caminho)[1].lower() in EXTENSOES


def coletar_arquivos(caminhos, recursivo):
    """Aceita arquivo ou pasta. Pasta: audios dela; com --recursivo, tambem subpastas."""
    saida = []
    vistos = set()
    for bruto in caminhos:
        caminho = os.path.abspath(bruto)
        if os.path.isfile(caminho):
            if caminho not in vistos:
                saida.append(caminho)
                vistos.add(caminho)
            continue
        if os.path.isdir(caminho):
            if recursivo:
                for raiz, _, nomes in os.walk(caminho):
                    for n in sorted(nomes):
                        p = os.path.join(raiz, n)
                        if e_audio(p) and p not in vistos:
                            saida.append(p)
                            vistos.add(p)
            else:
                try:
                    nomes = sorted(os.listdir(caminho))
                except OSError as e:
                    log("nao foi possivel ler a pasta %s: %s" % (caminho, e))
                    sys.exit(SAIDA_ARQUIVO)
                for n in nomes:
                    p = os.path.join(caminho, n)
                    if os.path.isfile(p) and e_audio(p) and p not in vistos:
                        saida.append(p)
                        vistos.add(p)
            continue
        log("nao encontrado: %s" % bruto)
        sys.exit(SAIDA_ARQUIVO)
    return saida


def duracao_wav(caminho):
    try:
        with wave.open(caminho, "rb") as w:
            taxa = float(w.getframerate()) or 1.0
            return w.getnframes() / taxa
    except Exception:
        return None


def converter_para_wav(origem, ffmpeg):
    """Plano B quando o PyAV nao abre o arquivo: ffmpeg -> wav 16 kHz mono."""
    fd, destino = tempfile.mkstemp(prefix="ditado_", suffix=".wav")
    os.close(fd)
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
           "-i", origem, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", destino]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as e:
        try:
            os.remove(destino)
        except OSError:
            pass
        raise RuntimeError("ffmpeg falhou ao iniciar: %s" % e)
    if proc.returncode != 0 or not os.path.isfile(destino) or os.path.getsize(destino) < 44:
        err = (proc.stderr or b"").decode("utf-8", "replace").strip()
        try:
            os.remove(destino)
        except OSError:
            pass
        raise RuntimeError("ffmpeg nao converteu %s%s" % (
            origem, (": " + err[:300]) if err else ""))
    return destino


def carregar_modelo(nome, device, compute_type):
    from faster_whisper import WhisperModel
    kw = {
        "device": device,
        "compute_type": compute_type,
        "local_files_only": True,
    }
    if device == "cpu":
        kw["cpu_threads"] = max(1, os.cpu_count() or 1)
    return WhisperModel(nome, **kw)


def parece_falta_de_modelo(exc):
    texto = str(exc).lower()
    marcas = (
        "local_files_only",
        "cannot find",
        "not found",
        "no such file",
        "is not a local folder",
        "outgoing traffic",
        "offline",
    )
    return any(m in texto for m in marcas)


def parece_falta_de_cuda(exc):
    texto = str(exc).lower()
    return any(m in texto for m in (
        "cublas", "cudnn", "cuda", "cublas64", "gpu",
    ))


def transcrever_arquivo(modelo, caminho, params, correcoes, ffmpeg, quiet=False):
    """Devolve dict com texto, segmentos e tempos. Tenta o caminho direto;
    se o decoder falhar, converte com ffmpeg e tenta de novo."""
    temporario = None
    alvo = caminho
    t0 = time.time()
    try:
        try:
            segs, info = modelo.transcribe(alvo, **params)
            segmentos = list(segs)
        except Exception as primeiro:
            if ffmpeg is None:
                raise RuntimeError(
                    "nao foi possivel ler %s (%s). wav PCM abre sem ffmpeg; "
                    "mp3, m4a, ogg/opus, mp4 e webm precisam do ffmpeg no PATH "
                    "(ou do PyAV com as libs de audio)."
                    % (caminho, primeiro)
                )
            if not quiet:
                log("decoder nativo falhou em %s; convertendo com ffmpeg..."
                    % os.path.basename(caminho))
            temporario = converter_para_wav(caminho, ffmpeg)
            alvo = temporario
            segs, info = modelo.transcribe(alvo, **params)
            segmentos = list(segs)
    finally:
        if temporario:
            try:
                os.remove(temporario)
            except OSError:
                pass

    gasto = time.time() - t0
    lista = []
    partes = []
    for s in segmentos:
        trecho = aplicar_correcoes((s.text or "").strip(), correcoes)
        if not trecho:
            continue
        lista.append({
            "inicio": round(float(s.start), 3),
            "fim": round(float(s.end), 3),
            "texto": trecho,
        })
        partes.append(trecho)
        if not quiet:
            log("  %.1f-%.1fs  %s" % (s.start, s.end, trecho[:120]))

    texto = " ".join(partes).strip()
    dur = getattr(info, "duration", None)
    if dur is None:
        dur = duracao_wav(caminho)
    idioma = getattr(info, "language", params.get("language"))
    return {
        "arquivo": caminho,
        "idioma": idioma,
        "duracao_audio": round(float(dur), 3) if dur is not None else None,
        "segundos_transcricao": round(gasto, 3),
        "texto": texto,
        "segmentos": lista,
    }


def _ts_srt(segundos):
    if segundos < 0:
        segundos = 0.0
    ms = int(round(segundos * 1000.0))
    h, resto = divmod(ms, 3600000)
    m, resto = divmod(resto, 60000)
    s, milli = divmod(resto, 1000)
    return "%02d:%02d:%02d,%03d" % (h, m, s, milli)


def _ts_vtt(segundos):
    return _ts_srt(segundos).replace(",", ".")


def formatar_srt(segmentos):
    linhas = []
    for i, s in enumerate(segmentos, 1):
        linhas.append(str(i))
        linhas.append("%s --> %s" % (_ts_srt(s["inicio"]), _ts_srt(s["fim"])))
        linhas.append(s["texto"])
        linhas.append("")
    return "\n".join(linhas).rstrip() + ("\n" if segmentos else "")


def formatar_vtt(segmentos):
    linhas = ["WEBVTT", ""]
    for s in segmentos:
        linhas.append("%s --> %s" % (_ts_vtt(s["inicio"]), _ts_vtt(s["fim"])))
        linhas.append(s["texto"])
        linhas.append("")
    return "\n".join(linhas).rstrip() + "\n"


def formatar_texto(resultados):
    if len(resultados) == 1:
        return resultados[0]["texto"] + ("\n" if resultados[0]["texto"] else "")
    blocos = []
    for r in resultados:
        blocos.append("=== %s ===" % r["arquivo"])
        blocos.append(r["texto"])
        blocos.append("")
    return "\n".join(blocos)


def gravar_saida(caminho, conteudo):
    pasta = os.path.dirname(os.path.abspath(caminho))
    if pasta and not os.path.isdir(pasta):
        os.makedirs(pasta)
    with open(caminho, "w", encoding="utf-8", newline="\n") as f:
        f.write(conteudo)


def montar_parser():
    p = argparse.ArgumentParser(
        prog="transcrever.py",
        description="Transcreve arquivos de audio locais com o Whisper deste repositorio.",
    )
    p.add_argument("entradas", nargs="+",
                   help="arquivo(s) de audio/video, ou pasta com eles")
    p.add_argument("--json", action="store_true",
                   help="stdout em JSON, com segmentos e timestamps")
    p.add_argument("--srt", action="store_true", help="stdout em SRT")
    p.add_argument("--vtt", action="store_true", help="stdout em WebVTT")
    p.add_argument("--saida", "--output", "-o", dest="saida",
                   help="grava o resultado neste arquivo (varios audios: pasta)")
    p.add_argument("--idioma", "--language", dest="idioma", default=None,
                   help="codigo do idioma (padrao: config.PARAMETROS['language'])")
    p.add_argument("--modelo", "--model", dest="modelo", default=None,
                   help="nome do modelo faster-whisper (padrao: config.MODELO)")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                   help="auto usa GPU se houver; senao CPU (padrao: auto)")
    p.add_argument("--compute-type", dest="compute_type", default=None,
                   help="ex.: int8, float32 (padrao: int8)")
    p.add_argument("--beam-size", dest="beam_size", type=int, default=None,
                   help="padrao: config.PARAMETROS['beam_size']")
    p.add_argument("--sem-vocabulario", "--no-glossary", dest="sem_vocabulario",
                   action="store_true",
                   help="nao le vocabulario.json")
    p.add_argument("--recursivo", action="store_true",
                   help="ao receber pasta, entra nas subpastas")
    p.add_argument("--quiet", action="store_true",
                   help="menos progresso no stderr")
    return p


def emitir(resultados, args, meta):
    if args.json:
        if len(resultados) == 1:
            corpo = dict(resultados[0])
            corpo.update(meta)
            texto = json.dumps(corpo, ensure_ascii=False, indent=2) + "\n"
        else:
            texto = json.dumps({
                "modelo": meta["modelo"],
                "device": meta["device"],
                "compute_type": meta["compute_type"],
                "arquivos": resultados,
            }, ensure_ascii=False, indent=2) + "\n"
    elif args.srt:
        if len(resultados) == 1:
            texto = formatar_srt(resultados[0]["segmentos"])
        else:
            partes = []
            for r in resultados:
                partes.append("NOTE %s" % r["arquivo"])
                partes.append(formatar_srt(r["segmentos"]).rstrip())
                partes.append("")
            texto = "\n".join(partes)
    elif args.vtt:
        if len(resultados) == 1:
            texto = formatar_vtt(resultados[0]["segmentos"])
        else:
            partes = ["WEBVTT", ""]
            for r in resultados:
                partes.append("NOTE %s" % r["arquivo"])
                partes.append("")
                for s in r["segmentos"]:
                    partes.append("%s --> %s" % (_ts_vtt(s["inicio"]), _ts_vtt(s["fim"])))
                    partes.append(s["texto"])
                    partes.append("")
            texto = "\n".join(partes)
    else:
        texto = formatar_texto(resultados)

    if args.saida:
        destino = args.saida
        varios = len(resultados) > 1
        if varios or (os.path.isdir(destino)):
            if not os.path.isdir(destino):
                os.makedirs(destino)
            ext = ".json" if args.json else ".srt" if args.srt else ".vtt" if args.vtt else ".txt"
            for r in resultados:
                base = os.path.splitext(os.path.basename(r["arquivo"]))[0]
                if args.json:
                    peca = dict(r)
                    peca.update(meta)
                    conteudo = json.dumps(peca, ensure_ascii=False, indent=2) + "\n"
                elif args.srt:
                    conteudo = formatar_srt(r["segmentos"])
                elif args.vtt:
                    conteudo = formatar_vtt(r["segmentos"])
                else:
                    conteudo = r["texto"] + ("\n" if r["texto"] else "")
                gravar_saida(os.path.join(destino, base + ext), conteudo)
            # varios arquivos: stdout ainda leva o consolidado, para o agente
            # nao precisar abrir a pasta se so quiser o texto.
        else:
            gravar_saida(destino, texto)

    sys.stdout.write(texto)
    sys.stdout.flush()


def main(argv=None):
    parser = montar_parser()
    args = parser.parse_args(argv)

    formatos = sum(1 for f in (args.json, args.srt, args.vtt) if f)
    if formatos > 1:
        log("use so um formato de saida: --json, --srt ou --vtt")
        return SAIDA_USO

    arquivos = coletar_arquivos(args.entradas, args.recursivo)
    if not arquivos:
        log("nenhum arquivo de audio encontrado")
        return SAIDA_ARQUIVO

    device = escolher_device(args.device)
    compute_type = escolher_compute_type(device, args.compute_type)
    modelo_nome = args.modelo or getattr(config, "MODELO", "large-v3-turbo")
    params_cfg = dict(getattr(config, "PARAMETROS", {}))
    idioma = args.idioma or params_cfg.get("language") or "pt"
    beam = args.beam_size if args.beam_size is not None else params_cfg.get("beam_size", 5)

    hotwords = initial_prompt = None
    correcoes = (None, {})
    if not args.sem_vocabulario:
        try:
            hotwords, initial_prompt, correcoes = carregar_vocabulario()
        except Exception as e:
            log("vocabulario.json ilegivel (%s); seguindo sem glossario" % e)

    params = {
        "language": idioma,
        "beam_size": beam,
        "vad_filter": params_cfg.get("vad_filter", True),
        "condition_on_previous_text": params_cfg.get("condition_on_previous_text", False),
    }
    if hotwords:
        params["hotwords"] = hotwords
    if initial_prompt:
        params["initial_prompt"] = initial_prompt

    ffmpeg = localizar_ffmpeg()
    if not args.quiet:
        log("dispositivo: %s/%s  modelo: %s  idioma: %s" % (
            device, compute_type, modelo_nome, idioma))
        if ffmpeg:
            log("ffmpeg: %s" % ffmpeg)
        else:
            log("ffmpeg: nao encontrado (wav PCM segue; outros formatos podem falhar)")

    t0 = time.time()
    try:
        modelo = carregar_modelo(modelo_nome, device, compute_type)
    except Exception as e:
        if device == "cuda" and args.device == "auto" and parece_falta_de_cuda(e):
            log("CUDA falhou (%s); caindo para CPU/int8" % str(e).split("\n")[0][:200])
            device = "cpu"
            compute_type = escolher_compute_type(device, args.compute_type)
            try:
                modelo = carregar_modelo(modelo_nome, device, compute_type)
            except Exception as e2:
                e = e2
            else:
                e = None
        if e is not None:
            if parece_falta_de_modelo(e):
                log("modelo '%s' nao esta no cache local." % modelo_nome)
                log("baixe uma vez, com internet:")
                log("  python -c \"from faster_whisper import download_model; download_model('%s')\""
                    % modelo_nome)
                log("detalhe: %s" % str(e).split("\n")[0][:300])
                return SAIDA_MODELO
            if device == "cuda" and parece_falta_de_cuda(e):
                log("falha ao abrir CUDA: %s" % str(e).split("\n")[0][:300])
                log("instale requirements-gpu.txt ou rode com --device cpu")
                return SAIDA_CUDA
            log("falha ao carregar o modelo: %s" % e)
            return SAIDA_MODELO

    if not args.quiet:
        log("modelo pronto em %.1fs" % (time.time() - t0))

    resultados = []
    falhas = 0
    for i, caminho in enumerate(arquivos, 1):
        if not args.quiet:
            log("[%d/%d] %s" % (i, len(arquivos), caminho))
        try:
            resultados.append(transcrever_arquivo(
                modelo, caminho, params, correcoes, ffmpeg, quiet=args.quiet))
        except Exception as e:
            falhas += 1
            log("ERRO em %s: %s" % (caminho, e))
            if not args.quiet:
                log(traceback.format_exc())
            resultados.append({
                "arquivo": caminho,
                "idioma": idioma,
                "duracao_audio": None,
                "segundos_transcricao": None,
                "texto": "",
                "segmentos": [],
                "erro": str(e),
            })

    meta = {
        "modelo": modelo_nome,
        "device": device,
        "compute_type": compute_type,
    }
    # se todos falharam, nao imprime um JSON de sucesso vazio como se tivesse ido
    if falhas == len(arquivos):
        if args.json:
            emitir(resultados, args, meta)
        return SAIDA_TRANSCRICAO

    emitir(resultados, args, meta)
    if falhas:
        return SAIDA_TRANSCRICAO
    return SAIDA_OK


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log("interrompido.")
        sys.exit(SAIDA_USO)
