# Manual 3D MRI annotation

The MRI annotation page works with a complete three-dimensional NIfTI volume.
Annotation is performed on two-dimensional slices; the saved labels are held
in one mask with the same dimensions as the MRI.

## Start the page

From the project directory, run:

```powershell
python -m http.server 8000 --directory docs
```

Open `http://127.0.0.1:8000/mri_annotator.html` in a browser.

## Annotation procedure

1. Select a `.nii` or `.nii.gz` MRI file.
2. Choose the axial, coronal or sagittal view.
3. Use the slice slider or arrow keys to move through the volume.
4. Select a label and draw with the brush. The eraser changes selected voxels
   back to background.
5. Use **Undo**, **Clear slice** or **Clear volume** when needed.
6. Select **Export mask** to download the complete annotation.

The mask uses unsigned 8-bit values. Zero is background and values 1-5 are
the annotation labels. The output keeps the dimensions, voxel spacing and
spatial transformation from the uploaded NIfTI file.

## Scope

- Input must be a single-file, three-dimensional NIfTI image.
- Paired `.hdr`/`.img` files and four-dimensional scans are not supported.
- The volume is processed in the browser and is not uploaded to a server.
- This is a research and teaching tool, not a clinical system.

NIfTI reading uses NIFTI-Reader-JS under its MIT license. A copy of the license
is stored with the browser runtime files.
