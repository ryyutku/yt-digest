@echo off
call C:\ProgramData\anaconda3\Scripts\activate.bat gpu
cd /d C:\Projects\yt-digest
start "" /B pythonw -m yt_digest.gui