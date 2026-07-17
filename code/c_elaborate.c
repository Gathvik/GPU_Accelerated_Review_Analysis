#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <time.h>

#define HASH_TABLE_SIZE 2000003  // prime number for our linear-probing hash table
#define MAX_LINE_LENGTH 2000000  // 2mb max line size to safely read entire json strings
#define ELABORATE_THRESHOLD 50
#define REVIEW_COUNT_THRESHOLD 5

typedef struct {
    char reviewer_id[32]; // accommodates amazon reviewer hashes
    int elaborate_count;
    long long total_elaborate_words;
} ReviewerStats;

ReviewerStats* hash_table = NULL;

// cpu djb2 hash function for pure c structures
unsigned long hash_string(const char* str) {
    unsigned long hash = 5381;
    int c;
    while ((c = *str++)) {
        hash = ((hash << 5) + hash) + c; // hash * 33 + c
    }
    return hash;
}

// open addressing hash table insert or update mechanism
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

// main function
int main(int argc, char** argv) {
    const char* filename = "../dataset.json";
    if (argc > 1) {
        filename = argv[1];
    }
    
    // allocate hash table on heap to avoid stack overflow
    hash_table = (ReviewerStats*)calloc(HASH_TABLE_SIZE, sizeof(ReviewerStats));
    if (!hash_table) {
        printf("Error: Failed to allocate CPU Hash table memory.\n");
        return 1;
    }
    
    FILE* file = fopen(filename, "r");
    if (!file) {
        printf("Error: Could not open dataset file %s\n", filename);
        free(hash_table);
        return 1;
    }
    
    char* line = (char*)malloc(MAX_LINE_LENGTH);
    if (!line) {
        printf("Error: Failed to allocate line read buffer.\n");
        fclose(file);
        free(hash_table);
        return 1;
    }
    
    printf("Scanning dataset for elaborate reviewers...\n");
    
    clock_t start_time = clock();
    int read_records = 0;
    
    while (fgets(line, MAX_LINE_LENGTH, file)) {
        read_records++;
        
        // 1. extract reviewer id
        char* id_pos = strstr(line, "\"reviewerID\":");
        if (!id_pos) continue; // skip malformed json record
        
        id_pos += 13; // jump past keyword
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
        
        // 3. count words, handling json escape sequences
        int word_count = 0;
        int in_word = 0;
        
        while (*text_pos) {
            // standard json escape break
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
        
        // 4. filter records that meet the elaborate threshold
        if (word_count >= ELABORATE_THRESHOLD) {
            update_reviewer(reviewer_id, word_count);
        }
    }
    
    fclose(file);
    free(line);
    
    clock_t end_time = clock();
    double exec_time = ((double)(end_time - start_time)) / CLOCKS_PER_SEC * 1000.0;
    
    // 5. save output
    int total_elaborate_candidates = 0;
    
    printf("\nELABORATE REVIEWERS DETAILS:\n");
    printf("Saving results to c_elaborate_output.txt...\n");
    
    FILE* out_file = fopen("c_elaborate_output.txt", "w");
    if (out_file) {
        fprintf(out_file, "%-20s | %-12s | %-15s\n", "Reviewer ID", "Review Count", "Avg Word Length");
        fprintf(out_file, "---------------------------------------------\n");
        
        // openmp part relies on identical printing comparisons so we output structured tables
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
    
    free(hash_table);
    return 0;
}
