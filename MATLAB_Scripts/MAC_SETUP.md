# MAC SETUP GUIDE
## BLE Multi-Device Scheduler for macOS

### ✅ **Prerequisites**

1. **MATLAB Installed** (any recent version - R2019a or newer recommended)
2. **No additional toolboxes required** for basic Q-learning
3. *Optional*: Deep Learning Toolbox (for DQN version)

---

## 🚀 **Quick Installation (2 Minutes)**

### Step 1: Download Files
Download all `.m` files to a folder (e.g., `~/Documents/MATLAB/BLE_Scheduler/`)

### Step 2: Add to MATLAB Path
```matlab
% In MATLAB Command Window:
cd ~/Documents/MATLAB/BLE_Scheduler/
addpath(pwd)
savepath  % Save for future sessions
```

### Step 3: Run Quick Test
```matlab
quick_test
```

**If you see results and plots → You're all set! ✅**

---

## 📁 **File Locations on Mac**

### Where Scripts Save Results
All `.mat` files automatically save to your **Desktop**:
```
~/Desktop/ble_rl_scheduler_results.mat
~/Desktop/ble_rl_complete_results.mat
~/Desktop/ble_qlearning_results.mat
~/Desktop/ble_dqn_scheduler_results.mat
~/Desktop/ble_comparison_results.mat
```

### How It Works
Scripts use this Mac-compatible code:
```matlab
outputDir = fullfile(getenv('HOME'), 'Desktop');
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end
outputFile = fullfile(outputDir, 'filename.mat');
save(outputFile, 'variable1', 'variable2');
```

---

## 🎯 **Recommended Workflow**

### First Time Users:
```matlab
% 1. Quick test (30 seconds)
quick_test

% 2. If successful, run full version (2-3 minutes)
ble_complete_standalone

% 3. Check your Desktop for results!
```

### Advanced Users:
```matlab
% Run individual scripts in order:
ble_multidevice_rl_scheduler  % Q-learning
ble_dqn_scheduler              % DQN (or fallback to Q-learning)
ble_comparison_analysis        % Compare all algorithms
```

---

## 🔧 **Mac-Specific Troubleshooting**

### Issue 1: "Permission Denied" When Saving
**Symptom:**
```
Error using save
Permission denied: ~/Desktop/file.mat
```

**Solution:**
```matlab
% Try Documents folder instead:
outputDir = fullfile(getenv('HOME'), 'Documents', 'MATLAB');
```

Or manually specify:
```matlab
outputDir = '/Users/YourUsername/Desktop';
```

---

### Issue 2: "Cannot Find File" Error
**Symptom:**
```
Error: File 'ble_complete_standalone.m' not found
```

**Solution:**
```matlab
% Check current directory
pwd

% Navigate to script location
cd ~/Documents/MATLAB/BLE_Scheduler/

% Or add to path
addpath('/path/to/your/scripts')
```

---

### Issue 3: Figures Not Appearing
**Symptom:** Script runs but no plots show up

**Solution:**
```matlab
% Enable figure display
set(0, 'DefaultFigureVisible', 'on');

% Or run with explicit figure creation
figure; % Before running script
```

---

### Issue 4: MATLAB Runs Slowly
**Symptom:** Training takes very long

**Solutions:**
1. **Reduce episodes** (for testing):
```matlab
% Edit config in script:
config.num_episodes = 50;  % Instead of 250
```

2. **Close other apps** to free memory

3. **Check Activity Monitor** - make sure MATLAB isn't throttled

---

### Issue 5: Deep Learning Toolbox Warning
**Symptom:**
```
Warning: Deep Learning Toolbox not available. 
Falling back to tabular Q-learning.
```

**This is OK!** The script automatically falls back to Q-learning, which works perfectly fine.

**To remove warning:**
- Install Deep Learning Toolbox (optional)
- Or just use `ble_complete_standalone.m` instead

---

## 💡 **Mac Performance Tips**

### 1. **Use Apple Silicon Optimization** (M1/M2/M3)
MATLAB runs natively on Apple Silicon. If you have Rosetta version:
- Download native Apple Silicon MATLAB from MathWorks
- Significant speedup for training

### 2. **Monitor Memory Usage**
```matlab
% Check memory
memory  % Shows available memory

% Clear workspace if needed
clear all
close all
```

### 3. **Parallel Processing** (if you have Parallel Computing Toolbox)
```matlab
% Use all cores
parpool('local', feature('numcores'))
```

---

## 📊 **Expected Performance on Mac**

### MacBook Air M1/M2:
- `quick_test`: 15-20 seconds
- `ble_complete_standalone`: 1-2 minutes
- `ble_multidevice_rl_scheduler`: 2-3 minutes

### MacBook Pro (Intel):
- `quick_test`: 30-40 seconds
- `ble_complete_standalone`: 3-4 minutes
- `ble_multidevice_rl_scheduler`: 4-5 minutes

### Mac Mini/iMac:
Similar to above based on chip (M-series vs Intel)

---

## 🎨 **Plot Display on Mac**

### Default Behavior:
- Plots appear in separate windows
- Can be saved manually (File → Save As)

### Automatic Plot Saving:
Add this to any script:
```matlab
% After creating figure
saveas(gcf, fullfile(getenv('HOME'), 'Desktop', 'training_plot.png'));
```

### Multiple Displays:
If using external monitor, plots may appear on secondary screen.

**Fix:**
```matlab
% Force plots to main screen
set(0, 'DefaultFigurePosition', [100, 100, 1200, 800]);
```

---

## 📚 **File Organization Tips**

### Recommended Folder Structure:
```
~/Documents/MATLAB/
└── BLE_Scheduler/
    ├── quick_test.m
    ├── ble_complete_standalone.m
    ├── ble_multidevice_rl_scheduler.m
    ├── ble_dqn_scheduler.m
    ├── ble_comparison_analysis.m
    ├── README.md
    └── QUICKSTART.md
```

### Results on Desktop:
```
~/Desktop/
├── ble_rl_complete_results.mat
├── ble_rl_scheduler_results.mat
└── (other result files)
```

---

## 🔐 **Security Notes**

### Gatekeeper / Notarization:
MATLAB scripts are safe - they're text files, not executables.

### File Permissions:
Scripts only:
- ✅ Read from script directory
- ✅ Write to Desktop
- ❌ No network access
- ❌ No system modifications

---

## ✨ **Mac-Specific Features**

### 1. **Spotlight Search**
After running, find results fast:
```
Cmd+Space → type "ble_rl" → Enter
```

### 2. **Quick Look Results**
```
Select .mat file → Press Space
```
Shows file info and variables

### 3. **Terminal Integration**
Can also run from Terminal:
```bash
cd ~/Documents/MATLAB/BLE_Scheduler
matlab -batch "quick_test"
```

---

## 🆘 **Getting Help**

### Check What Went Wrong:
```matlab
% See error details
lasterror

% Check MATLAB version
ver

% Check path
path
```

### Common Mac-Specific Issues:
1. ❌ "File not found" → Use `cd` to navigate to script folder
2. ❌ "Permission denied" → Desktop may have restrictions (use Documents instead)
3. ❌ Slow performance → Check Activity Monitor, close other apps
4. ❌ No plots → Check display settings, try `figure` command

---

## ✅ **Verification Checklist**

Before reporting issues, verify:

- [ ] MATLAB is installed and opens correctly
- [ ] Scripts are in a folder you can write to
- [ ] Current directory contains the `.m` files (`pwd` to check)
- [ ] Desktop is writable (test: `touch ~/Desktop/test.txt` in Terminal)
- [ ] No antivirus blocking MATLAB
- [ ] Sufficient disk space (check in About This Mac)

---

## 🎉 **You're Ready!**

Everything is configured for Mac. Just run:

```matlab
quick_test
```

Results will appear on your Desktop! 🚀

---

**Questions?** Check the main README.md or QUICKSTART.md
