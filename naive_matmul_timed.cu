#include<iostream>
#include<cuda_runtime.h>
using namespace std;

__global__ void matmul(int* mat_1, int* mat_2,int* mat_3, int M, int N, int common){
        int col = blockIdx.x * blockDim.x + threadIdx.x;
        int row = blockIdx.y * blockDim.y + threadIdx.y;

        if(row < M && col < N){
                int sum = 0;
                for(int k = 0; k < common; k++){
                        sum += mat_1[row * common + k] * mat_2[k * N + col];
                }

                mat_3[row * N + col] = sum;
        }
}

int main(){
        int M = 2;
        int N = 2;
        int common = 3;

        size_t size_1 = M * common * sizeof(int); //mat_1
        size_t size_2 = common * N * sizeof(int); //mat_2
        size_t size_3 = M * N * sizeof(int); //mat_3

//CPU memory allocation
        int mat_1_h[6] = {
           1, 2, 3,
           4, 5, 6
        }; //2x3

        int mat_2_h[6] = {
           7,  8,
           9,  10,
           11, 12
        }; //3x2

        int mat_3_h[4] = {0}; // 2X2

// GPU memory allocation
        int *mat_1_d, *mat_2_d, *mat_3_d;
        cudaMalloc(&mat_1_d, size_1);
        cudaMalloc(&mat_2_d, size_2);
        cudaMalloc(&mat_3_d, size_3);

//Sending data from Host to Device
        cudaMemcpy(mat_1_d, mat_1_h, size_1, cudaMemcpyHostToDevice);
        cudaMemcpy(mat_2_d, mat_2_h, size_2, cudaMemcpyHostToDevice);

                        //timings

//initializing the timestamps and allocating the heap memory.
	cudaEvent_t start, stop;
	cudaEventCreate(&start);
	cudaEventCreate(&stop);

//blocks and grids dimensions initializations.
        dim3 blocks(2,2);
        dim3 grids((N + blocks.x - 1)/blocks.x, (M + blocks.y - 1)/blocks.y);

//warmup for cuda context.
	for(int i = 0; i < 5; i++){
		matmul<<<grids, blocks>>>(mat_1_d, mat_2_d, mat_3_d, M, N, common);
	}

//kernel launch and start timestamp execution.
	cudaEventRecord(start);
        matmul<<<grids, blocks>>>(mat_1_d, mat_2_d, mat_3_d, M, N, common);
	cudaEventRecord(stop);

//CPU explcit synchronization
	cudaEventSynchronize(stop);

//elapsing time and fetching the start and stop.
	float ms = 0.0f;
	cudaEventElapsedTime(&ms, start, stop);
	cout << "Kernel time: " << ms << " ms\n";

//Sending data from Device to Host
        cudaMemcpy(mat_3_h, mat_3_d, size_3, cudaMemcpyDeviceToHost);

//Output
        for(int i = 0; i < M; i++){
                for(int j = 0; j < N; j++){
                        cout << mat_3_h[i * N + j] << " ";
                }

                cout << "\n";
        }
//Deallocation of memory
        cudaFree(mat_1_d);
        cudaFree(mat_2_d);
        cudaFree(mat_3_d);

	cudaEventDestroy(start);
	cudaEventDestroy(stop);
return 0;
}
