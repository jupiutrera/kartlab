@echo off
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
where cargo >nul 2>nul
if errorlevel 1 (
  echo Falta Rust. Instala rustup desde https://rustup.rs y abre este archivo otra vez.
  pause
  exit /b 1
)
cargo run --release
if errorlevel 1 pause
