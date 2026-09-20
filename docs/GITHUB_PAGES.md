# Publishing the project website

The website is a static project presentation. It shows saved predictions from
the held-out test set, evaluation results and training plots. The PyTorch model
and Gradio annotation application still run locally because GitHub Pages does
not provide a Python server.

## Publish from the docs folder

1. Push the complete project to a GitHub repository.
2. Open the repository on GitHub.
3. Select **Settings**, then **Pages**.
4. Under **Build and deployment**, choose **Deploy from a branch**.
5. Select the default branch, normally `main`.
6. Select the `/docs` folder and save.
7. Wait for the Pages deployment to finish.

For a project repository, the resulting address normally has this form:

```text
https://USERNAME.github.io/REPOSITORY/
```

The entry page is `docs/index.html`. The `.nojekyll` file keeps the static
assets unchanged during publication.

## Test locally

From the project root, run:

```powershell
python -m http.server 8000 --directory docs
```

Then open `http://127.0.0.1:8000` in a browser. Stop the server with `Ctrl+C`.
