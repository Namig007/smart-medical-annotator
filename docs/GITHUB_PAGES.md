# Publishing the browser application

The GitHub Pages version performs inference in the browser. The trained U-Net
is stored in ONNX format and executed with ONNX Runtime Web. It supports image
upload, five-organ prediction, display controls, reference metrics for the
packaged test slices, mask correction and PNG download. No Python server is
required after publication.

## Publish from the docs folder

1. Push the complete project to a GitHub repository.
2. Open the repository on GitHub.
3. Select **Settings**, then **Pages**.
4. Under **Build and deployment**, choose **Deploy from a branch**.
5. Select the default branch, normally `main`.
6. Select the `/docs` folder and save.
7. Wait for the Pages deployment to finish.

For a project repository, the address normally has this form:

```text
https://USERNAME.github.io/REPOSITORY/
```

The entry page is `docs/index.html`. The browser downloads the model on the
first visit, so the first load can take longer on a slow connection.

## Test locally

From the project root, run:

```powershell
python -m http.server 8000 --directory docs
```

Then open `http://127.0.0.1:8000` in a browser. Stop the server with `Ctrl+C`.

## Re-export the browser model

Install `onnx` and `onnxruntime`, then run:

```powershell
python multiorgan_extension/scripts/export_browser_model.py
```

The script checks the ONNX file and verifies that its predicted labels match
the PyTorch checkpoint.
