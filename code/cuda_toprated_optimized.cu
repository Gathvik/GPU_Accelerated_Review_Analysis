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

// structure to hold the final averaged result for a movie
struct MovieResult {
    string asin;        // amazon standard identification number (movie id)
    float avg_rating;   // average rating calculated
};

// helper to parse json for asin and rating
bool parseReviewLine(const string& line, string& asin, float& overall) {
    size_t asin_pos = line.find("\"asin\":");
    if (asin_pos == string::npos) return false;
    
    size_t asin_start = line.find("\"", asin_pos + 7);
    if (asin_start == string::npos) return false;
    asin_start++;
    size_t asin_end = line.find("\"", asin_start);
    if (asin_end == string::npos) return false;
    
    asin = line.substr(asin_start, asin_end - asin_start);
    
    // locate the overall field
    size_t overall_pos = line.find("\"overall\":");
    if (overall_pos == string::npos) return false;
    
    size_t overall_start = overall_pos + 10;

    // skip any potential whitespace
    while (overall_start < line.length() && (line[overall_start] == ' ' || line[overall_start] == '\t')) {
        overall_start++;
    }
    
    size_t overall_end = overall_start;

    // read the numeric rating including decimal point
    while (overall_end < line.length() && (isdigit(line[overall_end]) || line[overall_end] == '.')) {
        overall_end++;
    }
    
    // convert extracted string to float
    try {
        overall = stof(line.substr(overall_start, overall_end - overall_start));
    } catch (...) {
        return false;
    }
    return true;
}

// optimized cuda kernel: applies memory coalescing, shared memory buffering, warp-level reduction via __shfl, and divergence minimization
__global__ void aggregateRatingsOptimizedKernel(const int* movie_ids, const float* ratings, int size,
                                                float* sum_ratings, int* count_ratings, int stream_global_offset) {
    
    // optimization: shared memory - on-chip buffer holds per-block sums and counts to avoid repeated global memory writes
    __shared__ float sh_sums[256];
    __shared__ int sh_counts[256];

    int loc_id = threadIdx.x;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // zero out this thread's shared memory slot before accumulation begins
    sh_sums[loc_id] = 0.0f;
    sh_counts[loc_id] = 0;
    
    // optimization: memory coalescing - consecutive threads access consecutive addresses in movie_ids[] and ratings[] (structure of arrays layout)
    int my_movie_id = -1;
    float my_rating = 0.0f;
    int my_count = 0;
    
    if (tid < size) {
        my_movie_id = movie_ids[tid];
        my_rating = ratings[tid];
        my_count = 1;
    }
    
    // thread 0 broadcasts the base movie id for this block so all threads can compute shared memory offsets
    __shared__ int base_movie_id;
    if (loc_id == 0) {
        base_movie_id = (tid < size) ? my_movie_id : -1;
    }
    __syncthreads();
    
    // optimization: minimizing thread divergence - all threads in a fully out-of-bounds block exit together as one uniform branch
    if (base_movie_id == -1) return;
    
    // optimization: warp-level primitives - __shfl_down_sync performs a butterfly reduction across the 32-lane warp using register shuffles, no shared memory needed
    // this is a segmented reduction: values are accumulated only when neighbouring lanes share the same movie id
    for (int offset = 1; offset < 32; offset *= 2) {
        int next_id = __shfl_down_sync(0xffffffff, my_movie_id, offset);
        float next_rating = __shfl_down_sync(0xffffffff, my_rating, offset);
        int next_count = __shfl_down_sync(0xffffffff, my_count, offset);
        
        // only accumulate from an adjacent lane if it holds a review for the same movie
        if (my_movie_id != -1 && next_id == my_movie_id) {
            my_rating += next_rating;
            my_count += next_count;
        }
    }
    
    // optimization: warp-level primitives - __shfl_up_sync reads the movie id from the lane below to identify segment leaders without extra memory
    // a segment leader is either lane 0 or the first lane where the movie id changes
    int prev_id = __shfl_up_sync(0xffffffff, my_movie_id, 1);
    bool is_leader = (loc_id % 32 == 0) || (prev_id != my_movie_id);
    
    // optimization: shared memory - segment leaders write the warp-aggregated partial sums into shared memory, avoiding one global atomic per thread
    if (tid < size && is_leader && my_movie_id != -1) {
        int sh_index = my_movie_id - base_movie_id;
        atomicAdd(&sh_sums[sh_index], my_rating);
        atomicAdd(&sh_counts[sh_index], my_count);
    }
    
    // barrier: all warps must finish their shared memory writes before the coalesced global flush below
    __syncthreads();
    
    // optimization: shared memory reduces global bandwidth - each thread flushes exactly one slot, so the block makes at most 256 global atomic calls
    // instead of one atomicAdd per review, massively reducing global memory traffic
    if (sh_counts[loc_id] > 0) {
        int target_movie_id = base_movie_id + loc_id;
        atomicAdd(&sum_ratings[target_movie_id], sh_sums[loc_id]);
        atomicAdd(&count_ratings[target_movie_id], sh_counts[loc_id]);
    }
}

// main function
int main(int argc, char** argv) {
    // default dataset path if none provided via command line args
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
    
    // hash map to map asin string identifiers to sequential integer ids (0, 1, 2...)
    unordered_map<string, int> asin_to_id;
    vector<string> id_to_asin; // reverse mapping: id to asin
    
    // data preparation (cpu)
    cout << "Parsing JSON..." << endl;
    while (getline(file, line)) {
        string asin;
        float rating;
        
        if (parseReviewLine(line, asin, rating)) {
            // register new asins in our dictionary map
            if (asin_to_id.find(asin) == asin_to_id.end()) {
                asin_to_id[asin] = id_to_asin.size();
                id_to_asin.push_back(asin);
            }
            // populate host flat vectors
            h_movie_ids.push_back(asin_to_id[asin]);
            h_ratings.push_back(rating);
        }
    }
    file.close();
    
    int num_reviews = h_movie_ids.size();
    int num_movies = id_to_asin.size();
    
    cout << "Total reviews loaded: " << num_reviews << endl;
    cout << "Total unique movies found: " << num_movies << endl;
    
    if (num_reviews == 0) return 0; // terminate if no data

    // cuda memory allocation
    int* d_movie_ids;
    float* d_ratings;
    float* d_sum_ratings;
    int* d_count_ratings;
    
    // allocate device memory for inputs and outputs
    CUDA_CHECK_RETURN(cudaMalloc((void**)&d_movie_ids, num_reviews * sizeof(int)));
    CUDA_CHECK_RETURN(cudaMalloc((void**)&d_ratings, num_reviews * sizeof(float)));
    CUDA_CHECK_RETURN(cudaMalloc((void**)&d_sum_ratings, num_movies * sizeof(float)));
    CUDA_CHECK_RETURN(cudaMalloc((void**)&d_count_ratings, num_movies * sizeof(int)));
    
    // init to 0
    CUDA_CHECK_RETURN(cudaMemset(d_sum_ratings, 0, num_movies * sizeof(float)));
    CUDA_CHECK_RETURN(cudaMemset(d_count_ratings, 0, num_movies * sizeof(int)));
    
    // cuda events for timing measurement
    cudaEvent_t start, stop;
    CUDA_CHECK_RETURN(cudaEventCreate(&start));
    CUDA_CHECK_RETURN(cudaEventCreate(&stop));
    
    // optimization: cuda streams - 4 independent streams let host-to-device transfers and kernel execution overlap across chunks
    const int NUM_STREAMS = 4;
    cudaStream_t streams[NUM_STREAMS];
    for (int i = 0; i < NUM_STREAMS; i++) {
        CUDA_CHECK_RETURN(cudaStreamCreate(&streams[i]));
    }
    
    int threadsPerBlock = 256;
    int chunk_size = (num_reviews + NUM_STREAMS - 1) / NUM_STREAMS; // divide work evenly across streams
    
    // use events to track gpu execution time
    CUDA_CHECK_RETURN(cudaEventRecord(start));
    
    for (int i = 0; i < NUM_STREAMS; i++) {
        int offset = i * chunk_size;
        int size = std::min(chunk_size, num_reviews - offset);
        if (size <= 0) continue;
        
        int blocksPerChunk = (size + threadsPerBlock - 1) / threadsPerBlock;
        
        // optimization: cuda streams - async h2d transfers are non-blocking, allowing the next stream's transfer to begin while this stream's kernel runs
        CUDA_CHECK_RETURN(cudaMemcpyAsync(d_movie_ids + offset, h_movie_ids.data() + offset, size * sizeof(int), cudaMemcpyHostToDevice, streams[i]));
        CUDA_CHECK_RETURN(cudaMemcpyAsync(d_ratings + offset, h_ratings.data() + offset, size * sizeof(float), cudaMemcpyHostToDevice, streams[i]));
        
        // kernel is queued in the same stream immediately after its transfer, maintaining ordering within the stream
        aggregateRatingsOptimizedKernel<<<blocksPerChunk, threadsPerBlock, 0, streams[i]>>>(
            d_movie_ids + offset, d_ratings + offset, size, d_sum_ratings, d_count_ratings, offset
        );
    }
    
    // synchronize all streams before recording stop event
    for (int i = 0; i < NUM_STREAMS; i++) {
        CUDA_CHECK_RETURN(cudaStreamSynchronize(streams[i]));
    }
    
    CUDA_CHECK_RETURN(cudaEventRecord(stop));
    CUDA_CHECK_RETURN(cudaEventSynchronize(stop));
    
    float milliseconds = 0;
    CUDA_CHECK_RETURN(cudaEventElapsedTime(&milliseconds, start, stop));
    cout << "Execution time: " << milliseconds << " ms" << endl;
    
    CUDA_CHECK_RETURN(cudaEventDestroy(start));
    CUDA_CHECK_RETURN(cudaEventDestroy(stop));
    
    for (int i = 0; i < NUM_STREAMS; i++) {
        CUDA_CHECK_RETURN(cudaStreamDestroy(streams[i]));
    }
    
    // gather results from device
    vector<float> h_sum_ratings(num_movies);
    vector<int> h_count_ratings(num_movies);
    
    CUDA_CHECK_RETURN(cudaMemcpy(h_sum_ratings.data(), d_sum_ratings, num_movies * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK_RETURN(cudaMemcpy(h_count_ratings.data(), d_count_ratings, num_movies * sizeof(int), cudaMemcpyDeviceToHost));
    
    // cleanup gpu memory
    CUDA_CHECK_RETURN(cudaFree(d_movie_ids));
    CUDA_CHECK_RETURN(cudaFree(d_ratings));
    CUDA_CHECK_RETURN(cudaFree(d_sum_ratings));
    CUDA_CHECK_RETURN(cudaFree(d_count_ratings));
    
    // cpu reduction: average calculation
    vector<MovieResult> final_results;
    for (int i = 0; i < num_movies; i++) {
        if (h_count_ratings[i] > 0) {
            float avg = h_sum_ratings[i] / (float)h_count_ratings[i];
            final_results.push_back({id_to_asin[i], avg});
        }
    }
    
    // sort results in descending order by average rating
    sort(final_results.begin(), final_results.end(), [](const MovieResult& a, const MovieResult& b) {
        return a.avg_rating > b.avg_rating;
    });
    
    // print output
    cout << "\nTOP 10 RATED MOVIES (ASIN):" << endl;
    for (size_t i = 0; i < 10 && i < final_results.size(); i++) {
        cout << i + 1 << ". ASIN: " << final_results[i].asin 
             << " | Average Rating: " << final_results[i].avg_rating << endl;
    }
    
    CUDA_CHECK_RETURN(cudaDeviceReset());
    return 0;
}
