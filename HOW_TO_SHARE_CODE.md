# How to Share the Codebase

## Option 1: GitHub Repository (Recommended) ✅

### If you already have a GitHub repo:

1. **Add all files to git:**
```bash
cd /path/to/isaac-wild-go2-4
git add .
git commit -m "Complete codebase ready for IsaacGym deployment"
git push origin main
```

2. **Share the repository link:**
   - Give them: `https://github.com/jasmehsoccer/isaac-wild-go-trial-`
   - They can clone with: `git clone https://github.com/jasmehsoccer/isaac-wild-go-trial-.git`

### If creating a new repository:

1. **Create a new repo on GitHub** (or use existing)
2. **Push your code:**
```bash
cd /path/to/isaac-wild-go2-4
git init
git add .
git commit -m "Complete Isaac-Wild-Go2 codebase"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git push -u origin main
```

## Option 2: Compressed Archive (ZIP/TAR)

### Create a ZIP file:

**On Windows:**
```powershell
# In PowerShell, navigate to parent directory
cd C:\Users\jasme\Downloads
Compress-Archive -Path isaac-wild-go2-4 -DestinationPath isaac-wild-go2-4.zip
```

**On Linux/Mac:**
```bash
cd /path/to/parent/directory
zip -r isaac-wild-go2-4.zip isaac-wild-go2-4/
# OR
tar -czf isaac-wild-go2-4.tar.gz isaac-wild-go2-4/
```

### What to EXCLUDE (to reduce size):

**Important**: Exclude these to reduce file size:
- `__pycache__/` directories
- `.git/` directory (if not using git)
- `logs/` directory (training outputs)
- `*.pyc` files
- `isaacgym/` directory (they need to download separately)

**Create archive excluding unnecessary files:**
```bash
# On Linux/Mac
zip -r isaac-wild-go2-4.zip isaac-wild-go2-4/ \
    -x "*.pyc" \
    -x "*__pycache__*" \
    -x "*.git*" \
    -x "*logs/*" \
    -x "*isaacgym/*"
```

## Option 3: Cloud Storage

### Upload to:
- **Google Drive**: Upload ZIP, share link
- **Dropbox**: Upload ZIP, share link
- **OneDrive**: Upload ZIP, share link
- **WeTransfer**: Free file transfer service
- **RunPod**: If they have RunPod access, you can share the workspace

## Option 4: Direct Transfer

### Using SCP (if both have SSH access):
```bash
scp -r isaac-wild-go2-4/ user@remote-server:/path/to/destination/
```

### Using rsync:
```bash
rsync -avz isaac-wild-go2-4/ user@remote-server:/path/to/destination/
```

## 📦 What to Include

### ✅ MUST Include:
- `src/` - All source code
- `extern/` - External dependencies (rsl_rl, go2_sdk)
- `resources/` - Robot assets, URDF files, terrains
- `docs/` - Documentation
- `setup.sh` - Setup script
- `fix_numpy_compatibility.py` - NumPy fix
- `environment.yml` - Conda environment
- `requirements.txt` - Python dependencies
- `setup.py` - Package setup
- All `*.md` files - Documentation
- `README.md` - Project overview

### ❌ DON'T Include (they can get separately):
- `isaacgym/` - Too large, they download from NVIDIA
- `logs/` - Training outputs (too large)
- `.git/` - If not using git (optional)
- `__pycache__/` - Python cache (auto-generated)
- `*.pyc` - Compiled Python (auto-generated)

## 🚀 Recommended Approach

**Best Method**: GitHub Repository

1. **Push to GitHub** (you already have the repo)
2. **Share the link**: `https://github.com/jasmehsoccer/isaac-wild-go-trial-`
3. **They clone it**: `git clone https://github.com/jasmehsoccer/isaac-wild-go-trial-.git`
4. **They follow**: `SETUP_INSTRUCTIONS.md`

## 📝 Quick Share Commands

### For GitHub:
```bash
# Make sure you're in the project directory
cd /path/to/isaac-wild-go2-4

# Add all files
git add .

# Commit
git commit -m "Complete codebase ready for IsaacGym - includes all fixes and documentation"

# Push
git push origin main
```

### For ZIP file:
```bash
# Create ZIP excluding unnecessary files
zip -r isaac-wild-go2-4.zip . \
    -x "*.pyc" \
    -x "*__pycache__*" \
    -x "*.git*" \
    -x "*logs/*" \
    -x "*isaacgym/*" \
    -x "*.zip"
```

## 📋 Sharing Checklist

Before sharing, verify:
- [x] All source code present
- [x] All documentation included
- [x] Setup scripts included
- [x] Configuration files included
- [x] README.md updated
- [x] SETUP_INSTRUCTIONS.md included
- [x] No sensitive data (API keys, passwords)
- [x] No large unnecessary files

## 💡 Pro Tips

1. **Use .gitignore** to exclude unnecessary files automatically
2. **Create a release** on GitHub for stable versions
3. **Include a SHA256 checksum** for ZIP files to verify integrity
4. **Document the exact commit/version** they should use

