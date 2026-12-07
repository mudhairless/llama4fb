@echo off
REM build_lib.bat - build lib\libllama_fb.a (Windows)
REM Mirrors the root Makefile. Untested on Windows; written by hand.
REM
REM Prerequisites: FreeBASIC (fbc) on PATH.
REM Run from the repo root: build_lib.bat

if not exist lib mkdir lib

fbc -lib -x lib\libllama_fb.a src\llama_fb.bas vendor\fbejson\src\array.bas vendor\fbejson\src\object.bas vendor\fbejson\src\pair.bas vendor\fbejson\src\value.bas -i inc -i vendor\fbejson\inc -g -w all
if errorlevel 1 (
    echo Build failed.
    exit /b 1
)

echo Built: lib\libllama_fb.a
