CC = gcc
NVCC = nvcc

CFLAGS = -O3 -Wall
OMPFLAGS = -fopenmp
NVCCFLAGS = -O3

SRCDIR = code
BINDIR = bin

TARGETS = $(BINDIR)/c_elaborate $(BINDIR)/c_elaborate_openmp $(BINDIR)/cuda_toprated $(BINDIR)/cuda_toprated_optimized $(BINDIR)/cuda_reviewanalysis

all: $(BINDIR) $(TARGETS)

$(BINDIR):
	mkdir -p $(BINDIR)

$(BINDIR)/c_elaborate: $(SRCDIR)/c_elaborate.c
	$(CC) $(CFLAGS) $< -o $@

$(BINDIR)/c_elaborate_openmp: $(SRCDIR)/c_elaborate_openmp.c
	$(CC) $(CFLAGS) $(OMPFLAGS) $< -o $@

$(BINDIR)/cuda_toprated: $(SRCDIR)/cuda_toprated.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BINDIR)/cuda_toprated_optimized: $(SRCDIR)/cuda_toprated_optimized.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BINDIR)/cuda_reviewanalysis: $(SRCDIR)/cuda_reviewanalysis.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	rm -rf $(BINDIR)
