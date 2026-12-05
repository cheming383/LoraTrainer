@echo off
setlocal
cd /d "%~dp0.."
for %%D in (workspace resources\runtime resources\ai-toolkit resources\models\quality resources\models\Z-Image-Turbo resources\models\Z-Image resources\models\adapter resources\models\Qwen3-VL-4B-Instruct resources\models\Qwen3-VL-8B-Instruct resources\models\insightface\models\buffalo_l) do if not exist "%%D" mkdir "%%D"
echo Ready. See the project README.md for model and environment setup.
pause
