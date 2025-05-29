# -*- mode: python ; coding: utf-8 -*-

# ONNXExporter.spec

# Define block_cipher as None if you are not using bytecode encryption
block_cipher = None

a = Analysis(
    ['onnx_exporter_gui.py'],
    pathex=[],  # Usually not needed if .spec is in project root and run from there
    binaries=[],
    datas=[
        ('configs', 'configs'),
        ('ckpts', 'ckpts'),
        ('ldm', 'ldm'),
        # Add DejaVuSans.ttf if ldm.util.log_txt_as_img is used
        # ('data/DejaVuSans.ttf', 'data') # Example: Adjust path if needed
        # If taming-transformers or clip are vendored/local and not in site-packages:
        # ('path/to/your/taming-transformers/taming', 'taming'),
        # ('path/to/your/CLIP/clip', 'clip'),
    ],
    hiddenimports=[
        'torch',
        'numpy',
        'PIL',
        'omegaconf',
        'omegaconf.dictconfig', # Often needed by omegaconf
        'omegaconf.listconfig', # Often needed by omegaconf
        'yaml', # dependency of omegaconf
        'ldm.util',
        'ldm.models.diffusion.ddpm',
        'ldm.models.autoencoder',
        'ldm.cache_kv',
        'pytorch-lightning',
        'random',
        'traceback',
        'torch.nn.functional',
        'export_all_onnx',
        'tkinter',
        'tkinter.filedialog',
        'tkinter.messagebox',
        'threading',
        'argparse',
        'torchvision', # Often implicitly used
        'torchvision.transforms.functional',
        'einops',
        'taming', # If taming-transformers is a direct dependency
        'clip',   # If clip is a direct dependency
        'onnx2torch',
        # Add more as PyInstaller complains or based on import errors at runtime
        # Check for libraries used by 'ldm' submodules too.
        # For example, if ldm.modules.losses.identity_loss uses onnx2torch,
        # its sub-dependencies might need to be listed if not found.
        'scipy',
        'scipy.stats',
        'scipy.interpolate',
        'scipy.linalg',
        'cv2', # opencv-python
        'packaging', # from requirements.txt
        'kornia', # from requirements.txt
        'pytorch_lightning', # from requirements.txt
        'torchmetrics' # from requirements.txt
    ],
    hookspath=[],
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,  # Now defined
    noarchive=False
)
pyz = PYZ(
    a.pure,
    a.zipped_data,
    cipher=block_cipher  # Now defined
)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='ONNXExporter',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,  # Set to True for debugging GUI launch issues
    # icon='your_icon.ico'  # Optional: add an icon
)
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='ONNXExporter'
)