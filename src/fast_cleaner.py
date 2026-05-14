import ctypes
import os
import sys

# Determine the file extension based on the OS
if sys.platform.startswith('win'):
    lib_name = 'text_cleaner.dll'
elif sys.platform.startswith('darwin'):
    lib_name = 'libtext_cleaner.dylib'
else:
    lib_name = 'libtext_cleaner.so'

# Build the path to the compiled library
# We assume it's located in the cpp_extensions folder at the project root
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lib_path = os.path.join(base_dir, 'cpp_extensions', lib_name)

# Try to load the library
try:
    _cleaner_lib = ctypes.CDLL(lib_path)
    
    # Define the argument and return types for the C++ function
    # void clean_text(const char* input_text, char* output_text)
    _cleaner_lib.clean_text.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    _cleaner_lib.clean_text.restype = None
    
    _LIB_LOADED = True
except OSError:
    print(f"Warning: Could not load C++ extension at {lib_path}. "
          f"Please compile it. Falling back to Python implementation.")
    _LIB_LOADED = False


def fast_clean_text(text: str) -> str:
    """
    Cleans text by removing punctuation, lowercasing, and collapsing whitespace.
    Uses the highly optimized C++ extension if available, otherwise falls back to Python.
    """
    if not isinstance(text, str):
        return ""
        
    if _LIB_LOADED:
        # Encode to UTF-8 for C-strings
        input_bytes = text.encode('utf-8')
        # Create a buffer for the output (worst case, same length as input)
        output_buffer = ctypes.create_string_buffer(len(input_bytes) + 1)
        
        # Call the C++ function
        _cleaner_lib.clean_text(input_bytes, output_buffer)
        
        # Return the decoded string
        return output_buffer.value.decode('utf-8')
    else:
        # Python fallback implementation
        import re
        text = text.lower()
        # Keep only alphanumeric and space
        text = re.sub(r'[^a-z0-9\s]', '', text)
        # Collapse multiple spaces
        text = re.sub(r'\s+', ' ', text).strip()
        return text

if __name__ == "__main__":
    # Test the cleaner
    test_str = "  This is a REALLY messy String!!!   With numbers 123...   "
    print(f"Original: '{test_str}'")
    print(f"Cleaned : '{fast_clean_text(test_str)}'")
