@echo off
setlocal
if "%~1"=="" goto usage
if "%~2"=="" goto usage
if not "%~3"=="" goto usage
if not exist "%~dp0asr_runner.exe" (
    echo Missing asr_runner.exe. Run setup.cmd first. 1>&2
    exit /b 1
)
if exist "%~f2" goto exists
if exist "%~f2.timings.json" goto exists
"%~dp0asr_runner.exe" "%~dp0models\cohere-transcribe-2.0-nano-Q8_0.gguf" "%~f1" "%~f2"
exit /b %errorlevel%
:exists
echo Output or timings file already exists. Choose a new output name. 1>&2
exit /b 1
:usage
echo Usage: run.cmd input.wav output.txt 1>&2
exit /b 2
