#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cuda_runtime.h>

using namespace std;

#define CUDA_CHECK_RETURN(value) {           \
    cudaError_t _m_cudaStat = value;         \
    if (_m_cudaStat != cudaSuccess) {        \
         fprintf(stderr, "Error %s at line %d in file %s\n",              \
                 cudaGetErrorString(_m_cudaStat), __LINE__, __FILE__);    \
         exit(1);                                                         \
       } }

// Structure to hold the final averaged result for a movie
struct MovieResult {
    string asin;        // Amazon Standard Identification Number (Movie ID)
    float avg_rating;   // Average rating calculated
};

// helper to parse JSON for ASIN and rating
bool parseReviewLine(const string& line, string& asin, float& overall) {
    // Locate the "asin" field
    size_t asin_pos = line.find("\"asin\":");
    if (asin_pos == string::npos) return false;
    
    size_t asin_start = line.find("\"", asin_pos + 7);
    if (asin_start == string::npos) return false;
    asin_start++;
    size_t asin_end = line.find("\"", asin_start);
    if (asin_end == string::npos) return false;
    
    asin = line.substr(asin_start, asin_end - asin_start);
    
    // Locate the "overall" field
    size_t overall_pos = line.find("\"overall\":");
    if (overall_pos == string::npos) return false;
    
    size_t overall_start = overall_pos + 10;
    
    // Skip any potential whitespace
    while (overall_start < line.length() && (line[overall_start] == ' ' || line[overall_start] == '\t')) {
        overall_start++;
    }
    
    size_t overall_end = overall_start;
    // Read the numeric rating (including decimal point)
    while (overall_end < line.length() && (isdigit(line[overall_end]) || line[overall_end] == '.')) {
        overall_end++;
    }
    
    // Convert extracted string to float
    try {
        overall = stof(line.substr(overall_start, overall_end - overall_start));
    } catch (...) {
        return false;
    }
    
    return true;
}

// CUDA KERNEL: aggregate ratings
__global__ void aggregateRatingsKernel(const int* movie_ids, const float* ratings, int num_reviews,
                                       float* sum_ratings, int* count_ratings) {
    // Calculate global thread ID
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Ensure thread is within bounds
    if (tid < num_reviews) {
        int movie_id = movie_ids[tid];
        float rating = ratings[tid];
        
        // atomicAdd prevents race conditions
        atomicAdd(&sum_ratings[movie_id], rating);
        atomicAdd(&count_ratings[movie_id], 1);
    }
}

// main function
int main(int argc, char** argv) {
    // Default dataset path if none provided via command line args
    string filename = "../dataset.json";
    if (argc > 1) {
        filename = argv[1];
    }
    
    cout << "Reading dataset from: " << filename << endl;
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Error: Could not open dataset file. Make sure it exists." << endl;
        return 1;
    }
    
    string line;
    vector<int> h_movie_ids;
    vector<float> h_ratings;
    
    // Hash map to map ASIN string identifiers to sequential integer IDs (0, 1, 2...)
    unordered_map<string, int> asin_to_id;
    vector<string> id_to_asin; // Reverse mapping: ID -> ASIN
    
    // DATA PREPARATION (CPU)
    cout << "Parsing JSON..." << endl;
    while (getline(file, line)) {
        string asin;
        float rating;
        
        if (parseReviewLine(line, asin, rating)) {
            // Register new ASINs in our dictionary map
            if (asin_to_id.find(asin) == asin_to_id.end()) {
                asin_to_id[asin] = id_to_asin.size();
                id_to_asin.push_back(asin);
            }
            // Populate Host flat vectors
            h_movie_ids.push_back(asin_to_id[asin]);
            h_ratings.push_back(rating);
        }
    }
    file.close();
    
    int num_reviews = h_movie_ids.size();
    int num_movies = id_to_asin.size();
    
    cout << "Total reviews loaded: " << num_reviews << endl;
    cout << "Total unique movies found: " << num_movies << endl;
    
    if (num_reviews == 0) {
        return 0; // Terminate if no data
    }

    // CUDA MEMORY ALLOCATION
    int* d_movie_ids;
    float* d_ratings;
    float* d_sum_ratings;
    int* d_count_ratings;
    
    // Allocate device memory for inputs
    CUDA_CHECK_RETURN(cudaMalloc((void**)&d_movie_ids, num_reviews * sizeof(int)));
    CUDA_CHECK_RETURN(cudaMalloc((void**)&d_ratings, num_reviews * sizeof(float)));
    
    // Allocate device memory for outputs (one slot per unique movie)
    CUDA_CHECK_RETURN(cudaMalloc((void**)&d_sum_ratings, num_movies * sizeof(float)));
    CUDA_CHECK_RETURN(cudaMalloc((void**)&d_count_ratings, num_movies * sizeof(int)));
    
    // init to 0
    CUDA_CHECK_RETURN(cudaMemset(d_sum_ratings, 0, num_movies * sizeof(float)));
    CUDA_CHECK_RETURN(cudaMemset(d_count_ratings, 0, num_movies * sizeof(int)));
    
    // CUDA KERNEL EXECUTION & TIMING
    // Standard basic CUDA configuration
    int threadsPerBlock = 256;
    int blocksPerGrid = (num_reviews + threadsPerBlock - 1) / threadsPerBlock;
    
    // Use events to track GPU execution time
    cudaEvent_t start, stop;
    CUDA_CHECK_RETURN(cudaEventCreate(&start));
    CUDA_CHECK_RETURN(cudaEventCreate(&stop));
    
    cout << "Running kernel (Grid: " << blocksPerGrid << ", Block: " << threadsPerBlock << ")" << endl;
    
    // time both data transfer and execution
    CUDA_CHECK_RETURN(cudaEventRecord(start));
    
    // Transfer parsed data from Host to Device
    CUDA_CHECK_RETURN(cudaMemcpy(d_movie_ids, h_movie_ids.data(), num_reviews * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK_RETURN(cudaMemcpy(d_ratings, h_ratings.data(), num_reviews * sizeof(float), cudaMemcpyHostToDevice));
    
    aggregateRatingsKernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_movie_ids, d_ratings, num_reviews, d_sum_ratings, d_count_ratings
    );
    
    CUDA_CHECK_RETURN(cudaGetLastError());
    
    CUDA_CHECK_RETURN(cudaEventRecord(stop));
    CUDA_CHECK_RETURN(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK_RETURN(cudaEventElapsedTime(&milliseconds, start, stop));
    cout << "Execution time: " << milliseconds << " ms" << endl;
    
    CUDA_CHECK_RETURN(cudaEventDestroy(start));
    CUDA_CHECK_RETURN(cudaEventDestroy(stop));
    
    // GATHER RESULTS AND CLEANUP
    vector<float> h_sum_ratings(num_movies);
    vector<int> h_count_ratings(num_movies);
    
    CUDA_CHECK_RETURN(cudaMemcpy(h_sum_ratings.data(), d_sum_ratings, num_movies * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK_RETURN(cudaMemcpy(h_count_ratings.data(), d_count_ratings, num_movies * sizeof(int), cudaMemcpyDeviceToHost));
    
    // Cleanup GPU Memory mappings
    CUDA_CHECK_RETURN(cudaFree(d_movie_ids));
    CUDA_CHECK_RETURN(cudaFree(d_ratings));
    CUDA_CHECK_RETURN(cudaFree(d_sum_ratings));
    CUDA_CHECK_RETURN(cudaFree(d_count_ratings));
    
    // CPU REDUCTION / AVERAGE CALCULATION
    vector<MovieResult> final_results;
    for (int i = 0; i < num_movies; i++) {
        if (h_count_ratings[i] > 0) {
            float avg = h_sum_ratings[i] / (float)h_count_ratings[i];
            final_results.push_back({id_to_asin[i], avg});
        }
    }
    
    // Sort reviews in descending order by average rating
    sort(final_results.begin(), final_results.end(), [](const MovieResult& a, const MovieResult& b) {
        return a.avg_rating > b.avg_rating;
    });
    
    // PRINT OUTPUT
    cout << "\nTOP 10 RATED MOVIES (ASIN):" << endl;
    for (size_t i = 0; i < 10 && i < final_results.size(); i++) {
        cout << i + 1 << ". ASIN: " << final_results[i].asin 
             << " | Average Rating: " << final_results[i].avg_rating << endl;
    }
    
    CUDA_CHECK_RETURN(cudaDeviceReset());
    return 0;
}
