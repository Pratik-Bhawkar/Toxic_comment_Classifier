#include <iostream>
#include <string>
#include <cctype>
#include <algorithm>
#include <cstring>

// Export function for C ABI so it can be called from Python ctypes
extern "C" {

#ifdef _WIN32
    __declspec(dllexport)
#endif
    void clean_text(const char* input_text, char* output_text) {
        if (!input_text || !output_text) return;
        
        size_t len = std::strlen(input_text);
        size_t out_idx = 0;
        bool last_was_space = true;

        for (size_t i = 0; i < len; ++i) {
            unsigned char c = input_text[i];
            
            // Convert to lowercase
            c = std::tolower(c);
            
            // Keep alphanumeric characters and spaces
            if (std::isalnum(c)) {
                output_text[out_idx++] = c;
                last_was_space = false;
            } else if (std::isspace(c)) {
                // Collapse multiple spaces into one
                if (!last_was_space) {
                    output_text[out_idx++] = ' ';
                    last_was_space = true;
                }
            }
        }
        
        // Remove trailing space if it exists
        if (out_idx > 0 && output_text[out_idx - 1] == ' ') {
            out_idx--;
        }

        // Null-terminate the string
        output_text[out_idx] = '\0';
    }

}
