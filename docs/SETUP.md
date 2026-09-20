# Development Setup

These instructions prepare the Python environment used for image and mask
processing. Run all commands from the project root in PowerShell.

## 1. Confirm Python

```powershell
py --version
```

This project currently uses the installed Python 3.13 interpreter.

## 2. Create the virtual environment

```powershell
py -m venv .venv
```

## 3. Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

The PowerShell prompt should begin with `(.venv)`.

If PowerShell blocks the activation script, run this once in the current
PowerShell window and activate it again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 4. Install the basic packages

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

NumPy is used for array operations, Pillow for reading PNG files, Matplotlib
for figures, Gradio for the local website, and PyTorch for the U-Net model.

## 5. Verify the environment

```powershell
python -c "import numpy, PIL, matplotlib; print('Environment ready')"
```

The expected output is:

```text
Environment ready
```

## Manual annotation application

The manual annotation interface uses Gradio and runs in a local web browser:

```powershell
python .\manual_annotator.py
```

See `docs/MANUAL_ANNOTATION.md` for the drawing and validation instructions.

## Optional 3D Slicer

3D Slicer 5.12.3 is installed locally in `.tools/Slicer-5.12.3` as an optional
medical-image review tool. The `.tools` directory is not committed to Git
because it contains the installed application.

Check the installed version from PowerShell. Slicer is a Windows GUI
application, so its output is redirected to a text file before it is displayed:

```powershell
$versionFile = ".\.downloads\slicer-version.txt"
Start-Process ".\.tools\Slicer-5.12.3\Slicer.exe" -ArgumentList "--version" -Wait -RedirectStandardOutput $versionFile
Get-Content $versionFile
```

The expected output is:

```text
Slicer 5.12.3
```

Start the application with:

```powershell
& ".\.tools\Slicer-5.12.3\Slicer.exe"
```

The installer was downloaded from https://download.slicer.org/ and checked
against the SHA-512 checksum published on that page before installation.
