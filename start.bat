@echo off
echo Starting Cable Vision Inspector...

start "Cable Vision - App" cmd /k "cd /d %~dp0 && python app_ml.py"

timeout /t 3 /nobreak >nul

start "Cable Vision - Tunnel" cmd /k "ssh -i %USERPROFILE%\.ssh\id_ed25519 -o StrictHostKeyChecking=no -R 80:localhost:5001 ssh.localhost.run"

echo.
echo App is starting at: https://9cb625731cebed.lhr.life
echo.
echo You can close this window. Keep the other two windows open.
pause
