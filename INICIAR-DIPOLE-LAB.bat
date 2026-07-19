@echo off
title Dipole Lab (porta 8744)
cd /d "%~dp0"
echo Dipole Lab em http://localhost:8744  (Ctrl+C para parar)
start "" http://localhost:8744
python server.py
pause
