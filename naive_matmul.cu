#include<iostream> 
#include<cuda_runtime.h>
using namespace std;

__global__ void matmul(int* mat_1, int* mat_2,int* mat_3, int height, int width){
	int col = blockIdx.x * blockDim.x + threadIdx.x;
	int row = blockIdx.y * blockDim.y + threadIdx.y;

	if(row < height && col < width && row >= 0 && col >= 0){
		int sum = 0;
		for(int k = 0; k < height; k++){
			sum += mat_1[row * width + k] * mat_2[k * width + col];
		}

		mat_3[row * width + col] = sum;
	}
}

int main(){
	int height = 4;
	int width = 4;

	size_t size = height * width * sizeof(int);

//CPU memory allocation
	int mat_1_h[16] = {
    	   1,  2,  3,  4,
           5,  6,  7,  8,
           9,  10, 11, 12,
           13, 14, 15, 16
        }; // 4x4

	int mat_2_h[16] = {
           16, 15, 14, 13,
           12, 11, 10, 9,
           8,  7,  6,  5,
           4,  3,  2,  1
        }; // 4x4

	int mat_3_h[16] = {0}; // 4X4

// GPU memory allocation
	int *mat_1_d, *mat_2_d, *mat_3_d;
	cudaMalloc(&mat_1_d, size);
	cudaMalloc(&mat_2_d, size);
	cudaMalloc(&mat_3_d, size);

//Sending data from Host to Device
	cudaMemcpy(mat_1_d, mat_1_h, size, cudaMemcpyHostToDevice);
	cudaMemcpy(mat_2_d, mat_2_h, size, cudaMemcpyHostToDevice);

//kernel launch
	dim3 blocks(4,4);
	dim3 grids((width + blocks.x - 1)/blocks.x, (height + blocks.y - 1)/blocks.y);

	matmul<<<grids, blocks>>>(mat_1_d, mat_2_d, mat_3_d, height, width);

//Sending data from Device to Host
	cudaMemcpy(mat_3_h, mat_3_d, size, cudaMemcpyDeviceToHost);

// Output
	for(int i = 0; i < height; i++){
		for(int j = 0; j < width; j++){
			cout << mat_3_h[i * width + j] << " ";
		}

		cout << "\n";
	}
//Deallocation of memory
	cudaFree(mat_1_d);
	cudaFree(mat_2_d);
	cudaFree(mat_3_d);
return 0;
}
