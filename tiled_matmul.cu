#include<iostream>
#include<cuda_runtime.h>
#define TileSize 16
using namespace std;

__global__ void tiled_matmul(int* A, int* B, int* C, int M, int N, int K){
		int col = blockIdx.x * blockDim.x + threadIdx.x;
		int row = blockIdx.y * blockDim.y + threadIdx.y;

		__shared__ int tileA[TileSize][TileSize];
		__shared__ int tileB[TileSize][TileSize];

		int NumTile = (K + TileSize - 1)/TileSize;
		int sum = 0;
		for(int i=0; i<NumTile; i++){
			int acol = i * TileSize + threadIdx.x;
			int brow = i * TileSize + threadIdx.y;

			if(row < M && acol < K){

				tileA[threadIdx.y][threadIdx.x] = A[row * K + acol];
			}
			else{
				tileA[threadIdx.y][threadIdx.x] = 0;
			}

			if(brow < K && col < N){

				tileB[threadIdx.y][threadIdx.x] = B[brow * N + col];
			}
			else{
				tileB[threadIdx.y][threadIdx.x] = 0;
			}

			__syncthreads();

			for(int j=0; j<TileSize; j++){
				sum += tileA[threadIdx.y][j] * tileB[j][threadIdx.x];
			}
			__syncthreads();
		}

		if(row < M && col < N){

			C[row * N + col] = sum;
		}

	}

int main(){
	int M = 1024;
	int N = 512;
	int K = 2048;
//Sizes
	size_t sizeA = M * K * sizeof(int);
	size_t sizeB = K * N * sizeof(int);
	size_t sizeC = M * N * sizeof(int);

//CPU MEMORY ALLOCATION
	int* A_h = new int[M * K];
	int* B_h = new int[K * N];
	int* C_h = new int[M * N];

//INPUTS
	for(int i=0; i<M * K; i++) A_h[i] = 1;
	for(int i=0; i<K * N; i++) B_h[i] = 2;

//GPU MEMORY ALLOCATION
	int *A_d, *B_d, *C_d;
	cudaMalloc(&A_d, sizeA);
	cudaMalloc(&B_d, sizeB);
	cudaMalloc(&C_d, sizeC);

//Sending Data From Host to Device
	cudaMemcpy(A_d, A_h, sizeA, cudaMemcpyHostToDevice);
	cudaMemcpy(B_d, B_h, sizeB, cudaMemcpyHostToDevice);

//Threads & Blocks
	dim3 blocks(TileSize,TileSize);
	dim3 grids((N + blocks.x - 1)/blocks.x, (M + blocks.y - 1)/blocks.y);

//Kernel Launch
	tiled_matmul<<<grids, blocks>>>(A_d, B_d, C_d, M, N, K);

//Sending Data From Device to Host
	cudaMemcpy(C_h, C_d, sizeC, cudaMemcpyDeviceToHost);

//DEALLOCATING MEMORY FROM CPU AND GPU
	delete[] A_h;
	delete[] B_h;
	delete[] C_h;
	cudaFree(A_d);
	cudaFree(B_d);
	cudaFree(C_d);
return 0;
}
