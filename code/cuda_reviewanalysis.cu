#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cstdint>
#include <cuda_runtime.h>

using namespace std;

#define CUDA_CHECK_RETURN(value) {           \
    cudaError_t _m_cudaStat = value;         \
    if (_m_cudaStat != cudaSuccess) {        \
         fprintf(stderr, "Error %s at line %d in file %s\n",              \
                 cudaGetErrorString(_m_cudaStat), __LINE__, __FILE__);    \
         exit(1);                                                         \
       } }

// fnv-1a 32-bit hash parameters
const uint32_t FNV_PRIME = 16777619u;
const uint32_t FNV_OFFSET_BASIS = 2166136261u;

// 12288 elements fits well under the 64kb constant memory limit
#define HASH_TABLE_SIZE 12288

// constant memory arrays for lexicon lookup on the device
__constant__ uint32_t d_lex_keys[HASH_TABLE_SIZE];
__constant__ int8_t d_lex_vals[HASH_TABLE_SIZE];

// compute fnv-1a hash on the cpu
uint32_t hash_string(const string& str) {
    uint32_t hash = FNV_OFFSET_BASIS;
    for (char c : str) {
        hash ^= (uint8_t)tolower(c);
        hash *= FNV_PRIME;
    }
    return hash;
}

// compute fnv-1a hash on the device
__device__ uint32_t hash_device(const char* text, int len) {
    uint32_t hash = 2166136261u;
    for (int i = 0; i < len; i++) {
        char c = text[i];
        if (c >= 'A' && c <= 'Z') c = c + ('a' - 'A'); // tolower
        hash ^= (uint8_t)c;
        hash *= 16777619u;
    }
    return hash;
}

// lookup a word score in constant memory using open addressing
__device__ int lookup_lexicon(uint32_t key) {
    uint32_t idx = key % 12288; // hash table size
    uint32_t start_idx = idx;
    
    while (true) {
        uint32_t table_key = d_lex_keys[idx];
        if (table_key == key) {
            return d_lex_vals[idx]; 
        }
        if (table_key == 0) { // 0 represents an empty slot since cpu hash never assigns 0
            return 0; 
        }
        idx = (idx + 1) % 12288;
        if (idx == start_idx) break; // table full or looped
    }
    return 0;
}

// cuda kernel: sentiment analysis using n-gram sliding window
__global__ void analyzeSentimentKernel(const char* all_text, const unsigned long long* offsets, int num_reviews,
                                       int* out_positive, int* out_negative) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_reviews) return;
    
    unsigned long long start = offsets[tid];
    unsigned long long end = offsets[tid + 1];
    
    int local_score_x10 = 0;
    
    // n-gram sliding window bounds, tracks last 3 space-separated tokens
    int tok_starts[3] = {-1, -1, -1};
    int tok_ends[3] = {-1, -1, -1};
    
    int current_word_start = -1;
    
    for (unsigned long long i = start; i <= end; i++) {
        char c = (i < end) ? all_text[i] : ' '; // pad end with space
        
        // tokenize by whitespace
        if (c == ' ' || c == '\n' || c == '\t' || c == '\r') {
            if (current_word_start != -1) {
                // shift the token window down
                tok_starts[2] = tok_starts[1]; tok_ends[2] = tok_ends[1];
                tok_starts[1] = tok_starts[0]; tok_ends[1] = tok_ends[0];
                tok_starts[0] = current_word_start; tok_ends[0] = i;
                
                // check unigram (single token match)
                if (tok_starts[0] != -1) {
                    uint32_t h1 = hash_device(&all_text[tok_starts[0]], tok_ends[0] - tok_starts[0]);
                    int s1 = lookup_lexicon(h1);
                    local_score_x10 += s1;
                }
                
                // check bigram (token1 + token0) to catch phrases like "fed up"
                if (tok_starts[1] != -1) {
                    uint32_t h2 = 2166136261u;
                    for (int k = tok_starts[1]; k < tok_ends[1]; k++) {
                        char cc = all_text[k];
                        if (cc >= 'A' && cc <= 'Z') cc = cc + ('a' - 'A');
                        h2 ^= (uint8_t)cc; h2 *= 16777619u;
                    }
                    h2 ^= (uint8_t)' '; h2 *= 16777619u; // append manual space separator
                    for (int k = tok_starts[0]; k < tok_ends[0]; k++) {
                        char cc = all_text[k];
                        if (cc >= 'A' && cc <= 'Z') cc = cc + ('a' - 'A');
                        h2 ^= (uint8_t)cc; h2 *= 16777619u;
                    }
                    int s2 = lookup_lexicon(h2);
                    local_score_x10 += s2;
                }
                
                // check trigram (token2 + token1 + token0) to catch three-word phrases
                if (tok_starts[2] != -1) {
                    uint32_t h3 = 2166136261u;
                    for (int k = tok_starts[2]; k < tok_ends[2]; k++) {
                        char cc = all_text[k];
                        if (cc >= 'A' && cc <= 'Z') cc = cc + ('a' - 'A');
                        h3 ^= (uint8_t)cc; h3 *= 16777619u;
                    }
                    h3 ^= (uint8_t)' '; h3 *= 16777619u;
                    for (int k = tok_starts[1]; k < tok_ends[1]; k++) {
                        char cc = all_text[k];
                        if (cc >= 'A' && cc <= 'Z') cc = cc + ('a' - 'A');
                        h3 ^= (uint8_t)cc; h3 *= 16777619u;
                    }
                    h3 ^= (uint8_t)' '; h3 *= 16777619u;
                    for (int k = tok_starts[0]; k < tok_ends[0]; k++) {
                        char cc = all_text[k];
                        if (cc >= 'A' && cc <= 'Z') cc = cc + ('a' - 'A');
                        h3 ^= (uint8_t)cc; h3 *= 16777619u;
                    }
                    int s3 = lookup_lexicon(h3);
                    local_score_x10 += s3;
                }
                
                current_word_start = -1;
            }
        } else {
            if (current_word_start == -1) {
                current_word_start = i;
            }
        }
    }
    
    // tally scores into global positive or negative counters
    if (local_score_x10 > 0) {
        atomicAdd(out_positive, 1);
    } else if (local_score_x10 < 0) {
        atomicAdd(out_negative, 1);
    }
}

// strip quotes and return the inner review text string
bool parseReviewText(const string& line, string& text) {
    size_t text_pos = line.find("\"reviewText\":");
    if (text_pos == string::npos) return false;
    
    size_t text_start = line.find("\"", text_pos + 13);
    if (text_start == string::npos) return false;
    text_start++;
    
    // find valid un-escaped end of string bound
    size_t text_end = text_start;
    bool in_escape = false;
    while (text_end < line.length()) {
        if (!in_escape && line[text_end] == '\"') break;
        if (line[text_end] == '\\') in_escape = !in_escape;
        else in_escape = false;
        text_end++;
    }
    if (text_end >= line.length()) return false;
    
    text = line.substr(text_start, text_end - text_start);
    return true;
}

// main function
int main(int argc, char** argv) {
    // load lexicon
    ifstream lex_file("../vader_lexicon.txt");
    if (!lex_file.is_open()) {
        cerr << "Error: Could not open vader_lexicon.txt" << endl;
        return 1;
    }
    
    // local host arrays for constant memory transfer
    vector<uint32_t> h_keys(HASH_TABLE_SIZE, 0); // 0 is the empty slot marker
    vector<int8_t> h_vals(HASH_TABLE_SIZE, 0);
    
    string lex_line;
    int words_loaded = 0;
    while(getline(lex_file, lex_line)) {
        stringstream ss(lex_line);
        string word;
        float score;
        if (getline(ss, word, '\t') && (ss >> score)) {
            uint32_t key = hash_string(word);
            if (key == 0) key = 1; // prevent collision with empty marker
            int8_t int_score = (int8_t)(score * 10.0f);
            
            // open-addressing linear probe on cpu
            uint32_t idx = key % HASH_TABLE_SIZE;
            while (h_keys[idx] != 0 && h_keys[idx] != key) {
                idx = (idx + 1) % HASH_TABLE_SIZE;
            }
            h_keys[idx] = key;
            h_vals[idx] = int_score;
            words_loaded++;
        }
    }
    lex_file.close();
    cout << "Loaded " << words_loaded << " lexicon entries into memory." << endl;
    
    // copy lexicon into gpu constant memory
    CUDA_CHECK_RETURN(cudaMemcpyToSymbol(d_lex_keys, h_keys.data(), HASH_TABLE_SIZE * sizeof(uint32_t)));
    CUDA_CHECK_RETURN(cudaMemcpyToSymbol(d_lex_vals, h_vals.data(), HASH_TABLE_SIZE * sizeof(int8_t)));
    
    // load dataset
    string dataset_file = "../dataset.json";
    if (argc > 1) dataset_file = argv[1];
    
    ifstream ds_file(dataset_file);
    if (!ds_file.is_open()) {
        cerr << "Error: Could not open dataset JSON." << endl;
        return 1;
    }
    
    vector<char> h_all_text;
    vector<unsigned long long> h_offsets;
    
    string ds_line;
    h_offsets.push_back(0);
    
    // flatten all review texts into one contiguous char array
    cout << "Flattening reviews into one big array..." << endl;
    while (getline(ds_file, ds_line)) {
        string text;
        if (parseReviewText(ds_line, text)) {
            h_all_text.insert(h_all_text.end(), text.begin(), text.end());
            // add a boundary space between reviews
            h_all_text.push_back(' '); 
            h_offsets.push_back(h_all_text.size());
        }
    }
    ds_file.close();
    
    int num_reviews = h_offsets.size() - 1;
    cout << "Processed " << num_reviews << " reviews." << endl;
    if (num_reviews == 0) return 0;
    
    // cuda memory allocation
    char* d_all_text;
    unsigned long long* d_offsets;
    int* d_out_pos;
    int* d_out_neg;
    
    CUDA_CHECK_RETURN(cudaMalloc((void**)&d_all_text, h_all_text.size() * sizeof(char)));
    CUDA_CHECK_RETURN(cudaMalloc((void**)&d_offsets, h_offsets.size() * sizeof(unsigned long long)));
    CUDA_CHECK_RETURN(cudaMalloc((void**)&d_out_pos, sizeof(int)));
    CUDA_CHECK_RETURN(cudaMalloc((void**)&d_out_neg, sizeof(int)));
    
    // init counters to 0
    CUDA_CHECK_RETURN(cudaMemset(d_out_pos, 0, sizeof(int)));
    CUDA_CHECK_RETURN(cudaMemset(d_out_neg, 0, sizeof(int)));
    
    // transfer data from host to device
    CUDA_CHECK_RETURN(cudaMemcpy(d_all_text, h_all_text.data(), h_all_text.size() * sizeof(char), cudaMemcpyHostToDevice));
    CUDA_CHECK_RETURN(cudaMemcpy(d_offsets, h_offsets.data(), h_offsets.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    
    // cuda kernel execution and timing
    int threadsPerBlock = 256;
    int blocksPerGrid = (num_reviews + threadsPerBlock - 1) / threadsPerBlock;
    
    // use events to track gpu execution time
    cudaEvent_t start, stop;
    CUDA_CHECK_RETURN(cudaEventCreate(&start));
    CUDA_CHECK_RETURN(cudaEventCreate(&stop));
    
    cout << "Running kernel (Grid: " << blocksPerGrid << ", Block: " << threadsPerBlock << ")" << endl;
    CUDA_CHECK_RETURN(cudaEventRecord(start));
    
    analyzeSentimentKernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_all_text, d_offsets, num_reviews, d_out_pos, d_out_neg
    );
    
    CUDA_CHECK_RETURN(cudaGetLastError()); // catch any launch errors immediately
    
    CUDA_CHECK_RETURN(cudaEventRecord(stop));
    CUDA_CHECK_RETURN(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK_RETURN(cudaEventElapsedTime(&milliseconds, start, stop));
    cout << "Execution time: " << milliseconds << " ms" << endl;
    
    CUDA_CHECK_RETURN(cudaEventDestroy(start));
    CUDA_CHECK_RETURN(cudaEventDestroy(stop));
    
    // gather results and cleanup
    int h_out_pos = 0, h_out_neg = 0;
    CUDA_CHECK_RETURN(cudaMemcpy(&h_out_pos, d_out_pos, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK_RETURN(cudaMemcpy(&h_out_neg, d_out_neg, sizeof(int), cudaMemcpyDeviceToHost));
    
    // cleanup gpu memory
    CUDA_CHECK_RETURN(cudaFree(d_all_text));
    CUDA_CHECK_RETURN(cudaFree(d_offsets));
    CUDA_CHECK_RETURN(cudaFree(d_out_pos));
    CUDA_CHECK_RETURN(cudaFree(d_out_neg));
    
    cout << "\nDATASET SENTIMENT RESULTS:" << endl;
    cout << "Total Positive Reviews: " << h_out_pos << endl;
    cout << "Total Negative Reviews: " << h_out_neg << endl;
    cout << "Neutral Reviews       : " << (num_reviews - h_out_pos - h_out_neg) << endl;
    
    CUDA_CHECK_RETURN(cudaDeviceReset());
    return 0;
}
