#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include <omp.h>
//======================
// #define DEV_NO 0
// cudaDeviceProp prop;

#define logB 6
#define B 64
#define sqrB 4096
#define HalfB 32

const int INF = ((1 << 30) - 1);
int n, m, NUM_THREADS, n_origin;
int *Dist, *Dist_device[2];

void input(char *inFileName)
{
    FILE *file = fopen(inFileName, "rb");
    fread(&n, sizeof(int), 1, file);
    fread(&m, sizeof(int), 1, file);

    n_origin = n;
    n = (n + B - 1) & ~(B - 1);
    cudaMallocHost(&Dist, n * n * sizeof(int));

#pragma omp parallel
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            int accept = (i == j && i < n_origin);
            Dist[i * n + j] = (1 - accept) * INF;
        }
    }

    int pair[3];
    for (int i = 0; i < m; i++)
    {
        fread(pair, sizeof(int), 3, file);
        Dist[pair[0] * n + pair[1]] = pair[2];
    }
    fclose(file);
}

void output(char *outFileName)
{
    FILE *file = fopen(outFileName, "w");
    for (int i = 0; i < n_origin; i++)
    {
        fwrite(&Dist[i * n], sizeof(int), n_origin, file);
    }
    fclose(file);
    cudaFreeHost(Dist);
}

__global__ void cal_1(int Round, int n, int *Dist)
{
        __shared__ int Dist_s[64 * 65];
    int b_i = Round, b_j = Round;
    int i_glo = b_i * B + threadIdx.x;
    int j_glo = b_j * B + threadIdx.y;
    int i = threadIdx.x, j = threadIdx.y;

    Dist_s[i * 65 + j] = Dist[i_glo * n + j_glo];
    Dist_s[(i + 32) * 65 + j] = Dist[(i_glo + 32) * n + j_glo];
    Dist_s[i * 65 + (j + 32)] = Dist[i_glo * n + (j_glo + 32)];
    Dist_s[(i + 32) * 65 + (j + 32)] = Dist[(i_glo + 32) * n + (j_glo + 32)];

    __syncthreads();

    #pragma unroll
    for(int k = 0; k < 64; ++k){
        Dist_s[i * 65 + j] = min(Dist_s[i * 65 + k] + Dist_s[k * 65 + j], Dist_s[i * 65 + j]);
        Dist_s[(i + 32) * 65 + j] = min(Dist_s[(i + 32) * 65 + k] + Dist_s[k * 65 + j], Dist_s[(i + 32) * 65 + j]);
        Dist_s[i * 65 + (j + 32)] = min(Dist_s[i * 65 + k] + Dist_s[k * 65 + (j + 32)], Dist_s[i * 65 + (j + 32)]);
        Dist_s[(i + 32) * 65 + (j + 32)] = min(Dist_s[(i + 32) * 65 + k] + Dist_s[k * 65 + (j + 32)], Dist_s[(i + 32) * 65 + (j + 32)]);
        __syncthreads();
    }   

    Dist[i_glo * n + j_glo] = Dist_s[i * 65 + j];
    Dist[(i_glo + 32) * n + j_glo] = Dist_s[(i + 32) * 65 + j];
    Dist[i_glo * n + (j_glo + 32)] = Dist_s[i * 65 + (j + 32)];
    Dist[(i_glo + 32) * n + (j_glo + 32)] = Dist_s[(i + 32) * 65 + (j + 32)];
}

__global__ void cal_2(int Round, int n, int *Dist)
{
    __shared__ int Dist_ToP[64 * 65];
    __shared__ int Dist_FrP[64 * 65];
    int b_i = ((blockIdx.y + (blockIdx.y >= Round)) * (1 - blockIdx.x)) + (Round * blockIdx.x); 
    int b_j = (Round * (1 - blockIdx.x)) + ((blockIdx.y + (blockIdx.y >= Round)) * blockIdx.x);
    int i_glo = b_i * B + threadIdx.x;
    int j_glo = b_j * B + threadIdx.y;
    int i = threadIdx.x, j = threadIdx.y;
    int pivot = Round * 64;

    int dist_0 = Dist[i_glo * n + j_glo];
    int dist_1 = Dist[(i_glo + 32) * n + j_glo];
    int dist_2 = Dist[i_glo * n + (j_glo + 32)];
    int dist_3 = Dist[(i_glo + 32) * n + (j_glo + 32)];

    Dist_ToP[i * 65 + j] = Dist[(i_glo) * n + (pivot + j)];
    Dist_ToP[(i + 32) * 65 + j] = Dist[(i_glo + 32) * n + (pivot + j)];
    Dist_ToP[i * 65 + (j + 32)] = Dist[(i_glo) * n + (pivot + j + 32)];
    Dist_ToP[(i + 32) * 65 + (j + 32)] = Dist[(i_glo + 32) * n + (pivot + j + 32)];

    Dist_FrP[i * 65 + j] = Dist[(pivot + i) * n + (j_glo)];
    Dist_FrP[(i + 32) * 65 + j] = Dist[(pivot + i + 32) * n + (j_glo)];
    Dist_FrP[i * 65 + (j + 32)] = Dist[(pivot + i) * n + (j_glo + 32)];
    Dist_FrP[(i + 32) * 65 + (j + 32)] = Dist[(pivot + i + 32) * n + (j_glo + 32)];

    __syncthreads();

    #pragma unroll
    for(int k = 0; k < 64; ++k){
        dist_0 = min(Dist_ToP[i * 65 + k] + Dist_FrP[k * 65 + j], dist_0);
        dist_1 = min(Dist_ToP[(i + 32) * 65 + k] + Dist_FrP[k * 65 + j], dist_1);
        dist_2 = min(Dist_ToP[i * 65 + k] + Dist_FrP[k * 65 + (j + 32)], dist_2);
        dist_3 = min(Dist_ToP[(i + 32) * 65 + k] + Dist_FrP[k * 65 + (j + 32)], dist_3);
    }   

    Dist[i_glo * n + j_glo] = dist_0;
    Dist[(i_glo + 32) * n + j_glo] = dist_1;
    Dist[i_glo * n + (j_glo + 32)] = dist_2;
    Dist[(i_glo + 32) * n + (j_glo + 32)] = dist_3;
}

__global__ void cal_3(int Round, int n, int start, int *Dist)
{
    __shared__ int Dist_ToP[B * 65];
    __shared__ int Dist_FrP[B * 65];
    int b_i = (start + blockIdx.x);
    int b_j = (blockIdx.y + (blockIdx.y >= Round));
    int pivot = Round * B;
    int i = threadIdx.y, j = threadIdx.x;
    int i_glo = b_i * B + i;
    int j_glo = b_j * B + j;

    int dist_0 = Dist[i_glo * n + j_glo];
    int dist_1 = Dist[(i_glo + HalfB) * n + j_glo];
    int dist_2 = Dist[i_glo * n + (j_glo + HalfB)];
    int dist_3 = Dist[(i_glo + HalfB) * n + (j_glo + HalfB)];

    Dist_ToP[i * 65 + j] = Dist[(i_glo) * n + (pivot + j)];
    Dist_ToP[(i + HalfB) * 65 + j] = Dist[(i_glo + HalfB) * n + (pivot + j)];
    Dist_ToP[i * 65 + (j + HalfB)] = Dist[(i_glo) * n + (pivot + j + HalfB)];
    Dist_ToP[(i + HalfB) * 65 + (j + HalfB)] = Dist[(i_glo + HalfB) * n + (pivot + j + HalfB)];

    Dist_FrP[i * 65 + j] = Dist[(pivot + i) * n + (j_glo)];
    Dist_FrP[(i + HalfB) * 65 + j] = Dist[(pivot + i + HalfB) * n + (j_glo)];
    Dist_FrP[i * 65 + (j + HalfB)] = Dist[(pivot + i) * n + (j_glo + HalfB)];
    Dist_FrP[(i + HalfB) * 65 + (j + HalfB)] = Dist[(pivot + i + HalfB) * n + (j_glo + HalfB)];

    __syncthreads();

    #pragma unroll
    for(int k = 0; k < 64; ++k){
        dist_0 = min(Dist_ToP[i * 65 + k] + Dist_FrP[k * 65 + j], dist_0);
        dist_1 = min(Dist_ToP[(i + HalfB) * 65 + k] + Dist_FrP[k * 65 + j], dist_1);
        dist_2 = min(Dist_ToP[i * 65 + k] + Dist_FrP[k * 65 + (j + HalfB)], dist_2);
        dist_3 = min(Dist_ToP[(i + HalfB) * 65 + k] + Dist_FrP[k * 65 + (j + HalfB)], dist_3);
    }   

    Dist[i_glo * n + j_glo] = dist_0;
    Dist[(i_glo + HalfB) * n + j_glo] = dist_1;
    Dist[i_glo * n + (j_glo + HalfB)] = dist_2;
    Dist[(i_glo + HalfB) * n + (j_glo + HalfB)] = dist_3;
}

int main(int argc, char *argv[])
{
    input(argv[1]);

    dim3 block(HalfB, HalfB);
    int round = n / B;
    #pragma omp parallel num_threads(2)
    {
        int GPU_id = omp_get_thread_num();
        int start_blockRow = GPU_id * (round / 2);
        int num_blockRow = (1 - GPU_id) * (round / 2) + GPU_id * (round - round / 2);

        cudaSetDevice(GPU_id);
        cudaMalloc(&Dist_device[GPU_id], n * n * sizeof(int));

        cudaMemcpy(Dist_device[GPU_id] + (start_blockRow * B * n), Dist + (start_blockRow * B * n), num_blockRow * B * n * sizeof(int), cudaMemcpyHostToDevice);
        // cudaMemcpy(Dist_device[GPU_id], Dist, n * n * sizeof(int), cudaMemcpyHostToDevice);

        #pragma omp barrier
        for (int r = 0; r < round; ++r)
        {
            int copy = (r >= start_blockRow && r < (start_blockRow + num_blockRow)); // the pivot block is calculated by this GPU
            // for(int k = 0; k < B; ++k){
            //     cudaMemcpyPeer(Dist_device[1 - GPU_id] + (r * B * n) + k * n + r * B, 1 - GPU_id, Dist_device[GPU_id] + (r * B * n) + k * n + r * B, GPU_id, copy * B * sizeof(int));
            // }
            cudaMemcpyPeer(Dist_device[1 - GPU_id] + (r * B * n), 1 - GPU_id, Dist_device[GPU_id] + (r * B * n), GPU_id, copy * B * n * sizeof(int));
        #pragma omp barrier
            cal_1<<<dim3(1, 1), block>>>(r, n, Dist_device[GPU_id]);
            cal_2<<<dim3(2, round - 1), block>>>(r, n, Dist_device[GPU_id]);
            cal_3<<<dim3(num_blockRow, round - 1), block>>>(r, n, start_blockRow, Dist_device[GPU_id]);
        }
        cudaMemcpy(Dist + start_blockRow * B * n, Dist_device[GPU_id] + start_blockRow * B * n, num_blockRow * B * n * sizeof(int), cudaMemcpyDeviceToHost);
        cudaFree(Dist_device[GPU_id]);
    }

    output(argv[2]);
    return 0;
}
