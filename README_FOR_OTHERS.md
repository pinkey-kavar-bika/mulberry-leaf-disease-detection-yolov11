# 🌿 Mulberry Leaf Detection Project - User Guide

## 📦 What You Need

1. **Windows Laptop** (Windows 10 or 11)
2. **Python 3.8 or higher** (Download from https://www.python.org/downloads/)
3. **Internet Connection** (for first-time setup only)
4. **5 GB Free Space** on your laptop

---

## 🚀 Quick Start (3 Steps!)

### Step 1: Copy Project to Your Laptop

1. Insert the pendrive
2. Copy the entire `mulberry_project` folder
3. Paste it on your Desktop or Documents folder

**Example location:** `C:\Users\YourName\Desktop\mulberry_project`

---

### Step 2: Install Python (If Not Already Installed)

1. Go to: https://www.python.org/downloads/
2. Click "Download Python" (latest version)
3. **IMPORTANT:** During installation, CHECK ✅ "Add Python to PATH"
4. Click "Install Now"
5. Wait for installation to complete
6. Restart your computer

**Verify Installation:**
- Press `Windows Key + R`
- Type: `cmd` and press Enter
- Type: `python --version`
- You should see: `Python 3.x.x`

---

### Step 3: Run the Project

**Option A: Easy Way (Double-Click)**
1. Open the `mulberry_project` folder
2. Double-click `START_HERE.bat`
3. Follow the on-screen instructions
4. The app will open automatically in your browser

**Option B: Manual Way (Command Prompt)**

1. Open Command Prompt:
   - Press `Windows Key + R`
   - Type: `cmd`
   - Press Enter

2. Navigate to project folder:
   ```bash
   cd C:\Users\YourName\Desktop\mulberry_project
   ```
   (Replace with your actual folder path)

3. Install dependencies (first time only):
   ```bash
   pip install -r requirements.txt
   ```
   Wait 5-10 minutes for installation

4. Run the app:
   ```bash
   python app.py
   ```

5. Open your browser and go to:
   ```
   http://127.0.0.1:7860
   ```

---

## ✅ How to Use the App

1. **Upload Image**: Click "Upload" or drag & drop a leaf image
2. **Analyze**: Click "Analyze Leaf" button (or it analyzes automatically)
3. **View Results**: 
   - See if it's a Mulberry leaf or not
   - If mulberry, see if it's Healthy or Unhealthy
   - View confidence scores

---

## ⚠️ Troubleshooting

### "Python is not recognized"
- **Solution**: Python is not installed or not in PATH
- Install Python from python.org and check "Add Python to PATH"

### "pip is not recognized"
- **Solution**: Python installation is incomplete
- Reinstall Python with "Add Python to PATH" checked

### "Module not found" or "No module named..."
- **Solution**: Dependencies not installed
- Run: `pip install -r requirements.txt`

### "Port 7860 already in use"
- **Solution**: Another app is using that port
- Close other applications or restart your computer

### Models not found / "Model not loaded"
- **Solution**: Models folder might be missing
- Check if `models/mulberry_detection/weights/best.pt` exists
- If missing, you need to train models (see below)

---

## 🔧 If Models Are Missing

If the models folder is not included in the pendrive, you need to train them:

1. **Prepare dataset:**
   ```bash
   python scripts/prepare_data.py
   ```

2. **Train mulberry detection:**
   ```bash
   python scripts/train_mulberry_detection.py
   ```
   (Takes 2-4 hours on CPU)

3. **Train health classification:**
   ```bash
   python scripts/train_health_classification.py
   ```
   (Takes 2-3 hours on CPU)

4. **Then run the app:**
   ```bash
   python app.py
   ```

---

## 📋 What's Included

- ✅ **Trained Models** (if included in pendrive)
- ✅ **Web Application** (`app.py`)
- ✅ **All Required Scripts**
- ✅ **Configuration Files**
- ✅ **Documentation**

---

## 💡 Tips

1. **First Time Setup**: Takes 10-15 minutes (installing dependencies)
2. **After Setup**: Just double-click `START_HERE.bat` to run
3. **Internet Required**: Only for first-time dependency installation
4. **No Internet Needed**: After setup, works offline!

---

## 📞 Need Help?

1. Check `HOW_TO_RUN.txt` for detailed instructions
2. Read `README.md` for technical details
3. Make sure Python is installed correctly
4. Verify you're in the correct folder

---

## ✅ Checklist

Before running, make sure:
- [ ] Python is installed (`python --version` works)
- [ ] Project folder is copied to your laptop
- [ ] You're in the correct folder
- [ ] Dependencies are installed (`pip install -r requirements.txt`)
- [ ] Models exist (check `models/` folder)

---

**That's it! You're ready to use the Mulberry Leaf Detection System!** 🎉









