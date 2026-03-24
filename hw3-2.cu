#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda_runtime.h>
//======================
// #define DEV_NO 0
// cudaDeviceProp prop;

const int INF = ((1 << 30) - 1);
int n, m, NUM_THREADS, n_origin;
int *Dist, *Dist_device;

#define B 64
#define HalfB 32

void input(char *inFileName){
    FILE *file = fopen(inFileName, "rb");
    fread(&n, sizeof(int), 1, file);
    fread(&m, sizeof(int), 1, file);

    n_origin = n;
    n = (n + (B - 1)) & ~(B - 1);
    // cudaMallocHost(&Dist, n * n *sizeof(int));
    Dist = (int*)malloc(sizeof(int) * n * n);

    #pragma unroll
    for(int i = 0; i < n; i++){
        for(int j = 0; j < n; j++){
            Dist[i * n + j] = (i == j && i < n_origin) ? 0 : INF;
        }
    }

    int pair[3];
    for(int i = 0; i < m; i++){
        fread(pair, sizeof(int), 3, file);
        Dist[pair[0] * n + pair[1]] = pair[2];
    }
    fclose(file);
}

void output(char *outFileName){
    FILE *file = fopen(outFileName, "w");
    #pragma unroll
    for(int i = 0; i < n_origin; i++){
        fwrite(&Dist[i * n], sizeof(int), n_origin, file);
    }
    fclose(file);
    cudaFreeHost(Dist);
}


__global__ void cal_1(int Round, int n, int* Dist){
    __shared__ int Dist_s[B * B];
    int b_i = Round, b_j = Round;
    int i_glo = b_i * B + threadIdx.x;
    int j_glo = b_j * B + threadIdx.y;
    int i = threadIdx.x, j = threadIdx.y;

    Dist_s[i * B + j] = Dist[i_glo * n + j_glo];
    Dist_s[i * B + (j + HalfB)] = Dist[i_glo * n + (j_glo + HalfB)];
    Dist_s[(i + HalfB) * B + j] = Dist[(i_glo + HalfB) * n + j_glo];
    Dist_s[(i + HalfB) * B + (j + HalfB)] = Dist[(i_glo + HalfB) * n + (j_glo + HalfB)];

    __syncthreads();

    #pragma unroll 
    for(int k = 0; k < B; ++k){
        Dist_s[i * B + j] = min(Dist_s[i * B + k] + Dist_s[k * B + j], Dist_s[i * B + j]);
        Dist_s[i * B + (j + HalfB)] = min(Dist_s[i * B + k] + Dist_s[k * B + (j + HalfB)], Dist_s[i * B + (j + HalfB)]);
        Dist_s[(i + HalfB) * B + j] = min(Dist_s[(i + HalfB) * B + k] + Dist_s[k * B + j], Dist_s[(i + HalfB) * B + j]);
        Dist_s[(i + HalfB) * B + (j + HalfB)] = min(Dist_s[(i + HalfB) * B + k] + Dist_s[k * B + (j + HalfB)], Dist_s[(i + HalfB) * B + (j + HalfB)]);
        __syncthreads();
    }   

    Dist[i_glo * n + j_glo] = Dist_s[i * B + j];
    Dist[i_glo * n + (j_glo + HalfB)] = Dist_s[i * B + (j + HalfB)];
    Dist[(i_glo + HalfB) * n + j_glo] = Dist_s[(i + HalfB) * B + j];
    Dist[(i_glo + HalfB) * n + (j_glo + HalfB)] = Dist_s[(i + HalfB) * B + (j + HalfB)];
}

__global__ void cal_2(int Round, int n, int* Dist){
    __shared__ int Dist_ToP[B * B];
    __shared__ int Dist_FrP[B * B];
    int b_i = ((blockIdx.y + (blockIdx.y >= Round)) * (1 - blockIdx.x)) + (Round * blockIdx.x); 
    int b_j = (Round * (1 - blockIdx.x)) + ((blockIdx.y + (blockIdx.y >= Round)) * blockIdx.x);
    int i = threadIdx.y, j = threadIdx.x;
    int i_glo = b_i * B + i;
    int j_glo = b_j * B + j;
    int pivot = Round * B;

    int dist_0 = Dist[i_glo * n + j_glo];
    int dist_2 = Dist[i_glo * n + (j_glo + HalfB)];
    int dist_1 = Dist[(i_glo + HalfB) * n + j_glo];
    int dist_3 = Dist[(i_glo + HalfB) * n + (j_glo + HalfB)];

    Dist_ToP[i * B + (j + HalfB)] = Dist[(i_glo) * n + (pivot + j + HalfB)];
    Dist_ToP[i * B + j] = Dist[(i_glo) * n + (pivot + j)];
    Dist_ToP[(i + HalfB) * B + j] = Dist[(i_glo + HalfB) * n + (pivot + j)];
    Dist_ToP[(i + HalfB) * B + (j + HalfB)] = Dist[(i_glo + HalfB) * n + (pivot + j + HalfB)];

    Dist_FrP[i * B + j] = Dist[(pivot + i) * n + (j_glo)];
    Dist_FrP[i * B + (j + HalfB)] = Dist[(pivot + i) * n + (j_glo + HalfB)];
    Dist_FrP[(i + HalfB) * B + j] = Dist[(pivot + i + HalfB) * n + (j_glo)];
    Dist_FrP[(i + HalfB) * B + (j + HalfB)] = Dist[(pivot + i + HalfB) * n + (j_glo + HalfB)];

    __syncthreads();

    #pragma unroll 64
    for(int k = 0; k < B; ++k){
        dist_0 = min(Dist_ToP[i * B + k] + Dist_FrP[k * B + j], dist_0);
        dist_2 = min(Dist_ToP[i * B + k] + Dist_FrP[k * B + (j + HalfB)], dist_2);
        dist_1 = min(Dist_ToP[(i + HalfB) * B + k] + Dist_FrP[k * B + j], dist_1);
        dist_3 = min(Dist_ToP[(i + HalfB) * B + k] + Dist_FrP[k * B + (j + HalfB)], dist_3);
    }   

    Dist[i_glo * n + j_glo] = dist_0;
    Dist[i_glo * n + (j_glo + HalfB)] = dist_2;
    Dist[(i_glo + HalfB) * n + j_glo] = dist_1;
    Dist[(i_glo + HalfB) * n + (j_glo + HalfB)] = dist_3;
}

__global__ void cal_3(int Round, int n, int* Dist){
    __shared__ int Dist_ToP[B * B];
    __shared__ int Dist_FrP[B * B];
    int b_i = (blockIdx.x + (blockIdx.x >= Round)) * B;
    int b_j = (blockIdx.y + (blockIdx.y >= Round)) * B;
    int pivot = Round * B;
    int i = threadIdx.y, j = threadIdx.x;
    int i_glo = b_i + i;
    int j_glo = b_j + j;

    int dist_0 = Dist[i_glo * n + j_glo];
    int dist_2 = Dist[i_glo * n + (j_glo + HalfB)];
    int dist_1 = Dist[(i_glo + HalfB) * n + j_glo];
    int dist_3 = Dist[(i_glo + HalfB) * n + (j_glo + HalfB)];

    Dist_ToP[i * B + (j + HalfB)] = Dist[(i_glo) * n + (pivot + j + HalfB)];
    Dist_ToP[i * B + j] = Dist[(i_glo) * n + (pivot + j)];
    Dist_ToP[(i + HalfB) * B + j] = Dist[(i_glo + HalfB) * n + (pivot + j)];
    Dist_ToP[(i + HalfB) * B + (j + HalfB)] = Dist[(i_glo + HalfB) * n + (pivot + j + HalfB)];

    Dist_FrP[i * B + j] = Dist[(pivot + i) * n + (j_glo)];
    Dist_FrP[i * B + (j + HalfB)] = Dist[(pivot + i) * n + (j_glo + HalfB)];
    Dist_FrP[(i + HalfB) * B + j] = Dist[(pivot + i + HalfB) * n + (j_glo)];
    Dist_FrP[(i + HalfB) * B + (j + HalfB)] = Dist[(pivot + i + HalfB) * n + (j_glo + HalfB)];

    __syncthreads();

    #pragma unroll 64
    for(int k = 0; k < B; ++k){
        dist_0 = min(Dist_ToP[i * B + k] + Dist_FrP[k * B + j], dist_0);
        dist_2 = min(Dist_ToP[i * B + k] + Dist_FrP[k * B + (j + HalfB)], dist_2);
        dist_1 = min(Dist_ToP[(i + HalfB) * B + k] + Dist_FrP[k * B + j], dist_1);
        dist_3 = min(Dist_ToP[(i + HalfB) * B + k] + Dist_FrP[k * B + (j + HalfB)], dist_3);
    }   

    Dist[i_glo * n + j_glo] = dist_0;
    Dist[i_glo * n + (j_glo + HalfB)] = dist_2;
    Dist[(i_glo + HalfB) * n + j_glo] = dist_1;
    Dist[(i_glo + HalfB) * n + (j_glo + HalfB)] = dist_3;
}


int main(int argc, char* argv[]) {
    input(argv[1]);
    cudaMalloc(&Dist_device, n * n * sizeof(int));
    cudaMemcpy(Dist_device, Dist, n * n * sizeof(int), cudaMemcpyHostToDevice);

    dim3 block(HalfB, HalfB);
    int round = n / B;
    for (int r = 0; r < round; ++r) {
        cal_1<<<dim3(1, 1), block>>> (r, n, Dist_device);
        cal_2<<<dim3(2, round - 1), block>>> (r, n, Dist_device);
        cal_3<<<dim3(round - 1, round - 1), block>>> (r, n, Dist_device);
    }

    cudaMemcpy(Dist, Dist_device, n * n * sizeof(int), cudaMemcpyDeviceToHost);
    
    output(argv[2]);
    return 0;
}