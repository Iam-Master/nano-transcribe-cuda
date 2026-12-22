@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist .venv\Scripts\python.exe (
    python -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,12) and sys.maxsize>2**32 else 'Install 64-bit Python 3.12 and make sure python --version shows 3.12.')" || goto failed
)
where nvidia-smi >nul 2>nul || (
    echo No NVIDIA driver found. An NVIDIA RTX 30 series or newer GPU is required. 1>&2
    goto failed
)
if not exist asr_runner.exe (
    call "%~dp0build.cmd"
    if errorlevel 1 goto failed
)
if not exist .venv\Scripts\python.exe (
    python -m venv .venv
    if errorlevel 1 goto failed
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install --disable-pip-version-check numpy==2.5.5 || goto failed
"%PY%" -m pip install --disable-pip-version-check torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124 || goto failed
"%PY%" -c "import torch,sys; sys.exit('Requires an NVIDIA RTX 30 series or newer GPU (CUDA capability 8.6 or higher).') if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) < (8,6) else print(torch.cuda.get_device_name(0))" || goto failed
"%PY%" fetch_models.py || goto failed
"%PY%" prepare_engines.py || goto failed
echo Ready. Run run.cmd input.wav output.txt
popd
exit /b 0
:failed
popd
echo Setup failed. Check the error above. If a download was interrupted, run setup.cmd again. 1>&2
exit /b 1
