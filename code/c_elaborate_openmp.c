#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <omp.h>

#define HASH_TABLE_SIZE 2000003  // prime number for linear-probing hash table
#define ELABORATE_THRESHOLD 50
#define REVIEW_COUNT_THRESHOLD 5
#define MAX_RECORDS 2000000      // sufficient capacity for 1.69m reviews

typedef struct {
    char reviewer_id[32]; // accommodates amazon reviewer ids
    int elaborate_count;
    long long total_elaborate_words;
} ReviewerStats;

ReviewerStats* hash_table = NULL;

// cpu djb2 hash function structurally safe for c
unsigned long hash_string(const char* str) {
    unsigned long hash = 5381;
    int c;
    while ((c = *str++)) {
        hash = ((hash << 5) + hash) + c; // hash * 33 + c
    }
    return hash;
}

// open addressing hash table insert or update mechanism
// note: for openmp this function must be encapsulated in a critical region
void update_reviewer(const char* reviewer_id, int word_count) {
    if (!hash_table) return;
    
    unsigned long h = hash_string(reviewer_id);
    unsigned long idx = h % HASH_TABLE_SIZE;
    
    while (1) {
        // empty slot: new reviewer insertion
        if (hash_table[idx].elaborate_count == 0 && hash_table[idx].reviewer_id[0] == '\0') {
            strcpy(hash_table[idx].reviewer_id, reviewer_id);
            hash_table[idx].elaborate_count = 1;
            hash_table[idx].total_elaborate_words = word_count;
            return;
        }
        
        // exact match: update existing entry
        if (strcmp(hash_table[idx].reviewer_id, reviewer_id) == 0) {
            hash_table[idx].elaborate_count += 1;
            hash_table[idx].total_elaborate_words += word_count;
            return;
        }
        
        // collision: linear probe to next slot
        idx = (idx + 1) % HASH_TABLE_SIZE;
    }
}

void Usage(char* prog_name) {
    fprintf(stderr, "usage: %s <thread_count> [dataset_json_path]\n", prog_name);
    fprintf(stderr, "   thread_count is the number of openmp threads (e.g. 2, 4, 8, 16)\n");
    exit(0);
}

// main function
int main(int argc, char** argv) {
    if (argc < 2) Usage(argv[0]);
    
    // read thread count
    int thread_count = strtol(argv[1], NULL, 10);
    if (thread_count < 1) Usage(argv[0]);
    
    const char* filename = "../dataset.json";
    if (argc > 2) {
        filename = argv[2];
    }
    
    // allocate the hash table on heap
    hash_table = (ReviewerStats*)calloc(HASH_TABLE_SIZE, sizeof(ReviewerStats));
    if (!hash_table) {
        printf("Error: Failed to allocate CPU Hash table memory.\n");
        return 1;
    }
    
    // phase 1: read entire file into memory since line lengths vary
    FILE* file = fopen(filename, "r");
    if (!file) {
        printf("Error: Could not open dataset file %s\n", filename);
        free(hash_table);
        return 1;
    }
    
    fseek(file, 0, SEEK_END);
    long file_size = ftell(file);
    fseek(file, 0, SEEK_SET);
    
    printf("Reading %ld bytes into memory...\n", file_size);
    char* file_buffer = (char*)malloc(file_size + 1);
    char** lines = (char**)malloc(MAX_RECORDS * sizeof(char*));
    
    if (!file_buffer || !lines) {
        printf("Error: Not enough memory.\n");
        if (file_buffer) free(file_buffer);
        if (lines) free(lines);
        fclose(file);
        free(hash_table);
        return 1;
    }
    
    long read_bytes = fread(file_buffer, 1, file_size, file);
    if (read_bytes != file_size) {
        printf("Warning: Read bytes didn't map total file bytes.\n");
    }
    file_buffer[file_size] = '\0';
    fclose(file);
    
    // split buffer into line pointer array
    long num_lines = 0;
    lines[num_lines++] = file_buffer;
    for (long i = 0; i < file_size; i++) {
        if (file_buffer[i] == '\n') {
            file_buffer[i] = '\0'; // hard split buffer logically
            if (i + 1 < file_size && num_lines < MAX_RECORDS) {
                lines[num_lines++] = &file_buffer[i + 1];
            }
        }
    }
    printf("Loaded %ld lines into memory buffers.\n", num_lines);
    
    // phase 2: processing with openmp
    printf("Processing using %d threads...\n", thread_count);
    
    double start_time = omp_get_wtime();
    
    #pragma omp parallel for num_threads(thread_count) schedule(dynamic, 1000)
    for (long i = 0; i < num_lines; i++) {
        char* line = lines[i];
        
        // 1. extract reviewer id
        char* id_pos = strstr(line, "\"reviewerID\":");
        if (!id_pos) continue; 
        
        id_pos += 13; 
        while (*id_pos == ' ' || *id_pos == '\t' || *id_pos == ':') id_pos++;
        if (*id_pos == '"') id_pos++;
        
        char reviewer_id[32] = {0};
        int id_len = 0;
        while (*id_pos != '"' && *id_pos != '\0' && id_len < 31) {
            reviewer_id[id_len++] = *id_pos++;
        }
        reviewer_id[id_len] = '\0';
        
        // 2. find review text
        char* text_pos = strstr(line, "\"reviewText\":");
        if (!text_pos) continue;
        
        text_pos += 13;
        while (*text_pos == ' ' || *text_pos == '\t' || *text_pos == ':') text_pos++;
        if (*text_pos == '"') text_pos++;
        
        // 3. count words
        int word_count = 0;
        int in_word = 0;
        
        while (*text_pos) {
            if (*text_pos == '"' && *(text_pos - 1) != '\\') {
                break;
            }
            
            char c = *text_pos;
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                in_word = 0;
            } else {
                if (!in_word) {
                    word_count++;
                    in_word = 1;
                }
            }
            text_pos++;
        }
        
        // 4. save record safely using critical region to avoid concurrent hash map collisions
        if (word_count >= ELABORATE_THRESHOLD) {
            #pragma omp critical
            {
                update_reviewer(reviewer_id, word_count);
            }
        }
    }
    
    double end_time = omp_get_wtime();
    double exec_time = (end_time - start_time) * 1000.0;
    
    // phase 3: write results
    int total_elaborate_candidates = 0;
    
    printf("\nELABORATE REVIEWERS DETAILS:\n");
    char out_filename[256];
    sprintf(out_filename, "c_elaborate_openmp_output_%d.txt", thread_count);
    printf("Saving results to %s...\n", out_filename);
    
    FILE* out_file = fopen(out_filename, "w");
    if (out_file) {
        fprintf(out_file, "%-20s | %-12s | %-15s\n", "Reviewer ID", "Review Count", "Avg Word Length");
        fprintf(out_file, "---------------------------------------------\n");
        for (int i = 0; i < HASH_TABLE_SIZE; i++) {
            if (hash_table[i].reviewer_id[0] != '\0' && hash_table[i].elaborate_count >= REVIEW_COUNT_THRESHOLD) {
                double avg_len = (double)hash_table[i].total_elaborate_words / hash_table[i].elaborate_count;
                fprintf(out_file, "%-20s | %-12d | %-15.2f\n", 
                       hash_table[i].reviewer_id, 
                       hash_table[i].elaborate_count, 
                       avg_len);
                total_elaborate_candidates++;
            }
        }
        fclose(out_file);
    } else {
        printf("Error: Could not open output file.\n");
    }
    
    printf("\nTotal Identified Candidates: %d\n", total_elaborate_candidates);
    printf("Execution time: %.2f ms\n", exec_time);
    
    free(file_buffer);
    free(lines);
    free(hash_table);
    
    return 0;
}
