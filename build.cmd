@echo off
setlocal
pushd "%~dp0" || exit /b 1
zig c++ -O3 -std=c++17 -Wall -s -o asr_runner.exe asr_runner.cpp
set "result=%errorlevel%"
popd
exit /b %result%
