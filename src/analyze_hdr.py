import os
import glob
import json

def normalize_path(path):
    return os.path.normpath(path).replace('\\', '/')

def find_hdr_files(search_paths=None):
    if search_paths is None:
        search_paths = ["data/raw", "data/hdris", "hdris"]
    
    hdr_files = []
    
    for search_path in search_paths:
        if not os.path.exists(search_path):
            continue
            
        patterns = [
            f"{search_path}/**/*.hdr",
            f"{search_path}/**/*.exr",
            f"{search_path}/**/*.HDR",
            f"{search_path}/**/*.EXR",
        ]
        
        for pattern in patterns:
            found = glob.glob(pattern, recursive=True)
            hdr_files.extend(found)
    
    normalized = [normalize_path(f) for f in hdr_files]
    unique_files = list(set(normalized))
    
    print(f"Found {len(hdr_files)} total files")
    print(f"Found {len(unique_files)} unique HDR files")
    
    return unique_files

def main():
    print("Analyzing HDR files...")
    
    hdr_files = find_hdr_files()
    
    if not hdr_files:
        print("No HDR files found")
        return
    
    print(f"\nSample files:")
    for i, hdr in enumerate(sorted(hdr_files)[:10]):
        filename = os.path.basename(hdr)
        print(f"  {filename}")
    
    if len(hdr_files) > 10:
        print(f"  ... and {len(hdr_files) - 10} more")
    
    results = {
        'total_hdrs': len(hdr_files),
        'hdr_files': sorted(hdr_files)
    }
    
    output_file = 'hdr_analysis_results.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nTotal: {len(hdr_files)} HDR files")
    print(f"Saved to {output_file}")

if __name__ == "__main__":
    main()