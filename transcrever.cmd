@echo off
chcp 65001 >nul
rem Transcricao de arquivo para agentes. Nao sobe o servico de ditado, nao abre
rem janela extra: o processo transcreve, imprime e sai. Codigo de saida e o do
rem Python, para o agente ramificar.
rem
rem Caminhos ABSOLUTOS: quando um agente chama este .cmd, o diretorio corrente
rem nao e necessariamente o desta pasta.
"%~dp0.venv\Scripts\python.exe" -u "%~dp0transcrever.py" %*
exit /b %ERRORLEVEL%
