@echo off
cd /d "%~dp0.."
venv\Scripts\python.exe qr_app\qr_attendance_app.py
if errorlevel 1 pause
