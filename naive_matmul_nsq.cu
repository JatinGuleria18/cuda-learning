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
        int M = 1024;
        int N = 512;
	int common = 2048;

        size_t size_1 = M * common * sizeof(int); //mat_1
	size_t size_2 = common * N * sizeof(int); //mat_2
	size_t size_3 = M * N * sizeof(int); //mat_3

//CPU memory allocation
	int *mat_1_h = new int[M * common];
    	int *mat_2_h = new int[common * N];
    	int *mat_3_h = new int[M * N];

	for (int i = 0; i < M * common; i++) mat_1_h[i] = 1;
        for (int i = 0; i < common * N; i++) mat_2_h[i] = 2;
// GPU memory allocation
        int *mat_1_d, *mat_2_d, *mat_3_d;
        cudaMalloc(&mat_1_d, size_1);
        cudaMalloc(&mat_2_d, size_2);
        cudaMalloc(&mat_3_d, size_3);

//Sending data from Host to Device
        cudaMemcpy(mat_1_d, mat_1_h, size_1, cudaMemcpyHostToDevice);
        cudaMemcpy(mat_2_d, mat_2_h, size_2, cudaMemcpyHostToDevice);

//kernel launch
        dim3 blocks(16,16);
        dim3 grids((N + blocks.x - 1)/blocks.x, (M + blocks.y - 1)/blocks.y);

        matmul<<<grids, blocks>>>(mat_1_d, mat_2_d, mat_3_d, M, N, common);

//Sending data from Device to Host
        cudaMemcpy(mat_3_h, mat_3_d, size_3, cudaMemcpyDeviceToHost);

// Output
        cout << "mat_3_h[0] = " << mat_3_h[0] << "\n";
        cout << "mat_3_h[last] = " << mat_3_h[M * N - 1] << "\n";
//Deallocation of memory
        cudaFree(mat_1_d);
        cudaFree(mat_2_d);
        cudaFree(mat_3_d);
	delete[] mat_1_h;
        delete[] mat_2_h;
        delete[] mat_3_h;
return 0;
}
