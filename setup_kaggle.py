#!/usr/bin/env python3
"""
Helper script to setup Kaggle credentials
Run this before download_data.py if you haven't set up Kaggle API
"""

import os
import json
import sys

def setup_kaggle():
    """Interactive setup for Kaggle credentials"""
    
    print("\n" + "="*70)
    print("KAGGLE API CREDENTIALS SETUP")
    print("="*70)
    
    print("\nThis script will help you setup Kaggle API credentials.")
    print("\nYou need a Kaggle account to download datasets.")
    print("If you don't have one, create it at: https://www.kaggle.com/")
    
    print("\n" + "-"*70)
    print("INSTRUCTIONS:")
    print("-"*70)
    print("1. Go to https://www.kaggle.com/")
    print("2. Sign in to your account")
    print("3. Click on your profile picture (top right)")
    print("4. Go to 'Account' or 'Settings'")
    print("5. Scroll down to 'API' section")
    print("6. Click 'Create New API Token'")
    print("7. This downloads 'kaggle.json' with your credentials")
    print("-"*70)
    
    choice = input("\nHave you downloaded kaggle.json? (yes/no): ").strip().lower()
    
    if choice not in ['yes', 'y']:
        print("\n[INFO] Please download kaggle.json first and run this script again.")
        sys.exit(0)
    
    kaggle_dir = os.path.expanduser('~/.kaggle')
    kaggle_json_path = os.path.join(kaggle_dir, 'kaggle.json')
    
    print("\n" + "-"*70)
    print("SETUP OPTIONS:")
    print("-"*70)
    print("1. I've already placed kaggle.json in ~/.kaggle/")
    print("2. I want to provide the path to kaggle.json")
    print("3. I want to enter credentials manually")
    print("-"*70)
    
    option = input("\nChoose an option (1/2/3): ").strip()
    
    if option == '1':
        if os.path.exists(kaggle_json_path):
            os.chmod(kaggle_json_path, 0o600)
            print("\n[SUCCESS] Kaggle credentials are already configured!")
            print(f"Location: {kaggle_json_path}")
            return True
        else:
            print(f"\n[ERROR] kaggle.json not found at {kaggle_json_path}")
            print("Please choose option 2 or 3")
            return False
    
    elif option == '2':
        json_path = input("\nEnter the full path to kaggle.json: ").strip()
        
        # Remove quotes if user copied path with quotes
        json_path = json_path.strip('"').strip("'")
        
        if not os.path.exists(json_path):
            print(f"\n[ERROR] File not found: {json_path}")
            return False
        
        # Verify it's valid JSON
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
                if 'username' not in data or 'key' not in data:
                    print("\n[ERROR] Invalid kaggle.json format")
                    return False
        except json.JSONDecodeError:
            print("\n[ERROR] Invalid JSON file")
            return False
        
        # Create .kaggle directory and copy file
        os.makedirs(kaggle_dir, exist_ok=True)
        
        import shutil
        shutil.copy(json_path, kaggle_json_path)
        os.chmod(kaggle_json_path, 0o600)
        
        print(f"\n[SUCCESS] Kaggle credentials configured!")
        print(f"Credentials copied to: {kaggle_json_path}")
        return True
    
    elif option == '3':
        print("\n" + "-"*70)
        print("MANUAL CREDENTIALS ENTRY")
        print("-"*70)
        print("Your credentials are in the kaggle.json file you downloaded.")
        print("Open it with a text editor to see your username and key.")
        print("-"*70)
        
        username = "charansrinivas"
        key = "KGAT_e94ad200e7b378b416eca6217ab79237"
        
        if not username or not key:
            print("\n[ERROR] Username and key cannot be empty")
            return False
        
        # Create credentials
        os.makedirs(kaggle_dir, exist_ok=True)
        
        kaggle_config = {
            "username": username,
            "key": key
        }
        
        with open(kaggle_json_path, 'w') as f:
            json.dump(kaggle_config, f, indent=2)
        
        os.chmod(kaggle_json_path, 0o600)
        
        print(f"\n[SUCCESS] Kaggle credentials configured!")
        print(f"Credentials saved to: {kaggle_json_path}")
        return True
    
    else:
        print("\n[ERROR] Invalid option")
        return False

def verify_kaggle_setup():
    """Verify that Kaggle API is working"""
    print("\n" + "="*70)
    print("VERIFYING KAGGLE API")
    print("="*70)
    
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        
        print("\n[SUCCESS] Kaggle API is working correctly!")
        
        # Try to get user info
        try:
            print(f"[INFO] Authenticated as: {api.read_config_file()['username']}")
        except:
            pass
        
        return True
        
    except Exception as e:
        print(f"\n[ERROR] Kaggle API verification failed: {e}")
        return False

if __name__ == "__main__":
    print("\n" + "="*70)
    print("KAGGLE CREDENTIALS SETUP WIZARD")
    print("="*70)
    
    if setup_kaggle():
        print("\n" + "="*70)
        if verify_kaggle_setup():
            print("\n[SUCCESS] Setup complete! You can now download datasets from Kaggle.")
            print("\nNext step: Run 'python download_data.py' to download VGGFace2")
        else:
            print("\n[WARNING] Setup complete but verification failed.")
            print("Please check your credentials and try again.")
    else:
        print("\n[ERROR] Setup failed. Please try again.")
    
    print("="*70 + "\n")