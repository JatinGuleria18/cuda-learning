#include<iostream>
#include<cuda_runtime.h>
using namespace std;

__global__ void transpose(int* A, int* out, int height, int width){
	int col = blockIdx.x * blockDim.x + threadIdx.x;
	int row = blockIdx.y * blockDim.y + threadIdx.y;

	if(row < height && col < width){
		out[col * height + row] = A[row * width + col];
	}
}

int main(){
	int height = 1024;
	int width = 512;

	size_t size_A = height * width * sizeof(int);
	size_t size_out = width * height * sizeof(int);

//CPU memory allocation;
	int* A_h = new int[height * width];
	int* out_h = new int[width * height];

//inputs
	for(int i=0; i<height*width; i++){
		A_h[i] = i;
	}
//GPU memory allocation.
	int *A_d, *out_d;
	cudaMalloc(&A_d, size_A);
	cudaMalloc(&out_d, size_out);

//Sending Data From Host to Device.
	cudaMemcpy(A_d, A_h, size_A, cudaMemcpyHostToDevice);

                //timings
	cudaEvent_t start, stop;
	cudaEventCreate(&start);
	cudaEventCreate(&stop);

//Threads and Block
	dim3 blocks(16,16);
	dim3 grid((width + blocks.x - 1) / blocks.x, (height + blocks.y - 1) / blocks.y);

//CUDA context
	for(int i=0; i<5; i++){
		transpose<<<grid,blocks>>>(A_d, out_d, height, width);
	}

//kernel launch
	cudaEventRecord(start);
		transpose<<<grid,blocks>>>(A_d, out_d, height, width);
	cudaEventRecord(stop);

//CPU explcit synchronization
	cudaEventSynchronize(stop);

//elapsing time and fetching the start and stop.
	float ms = 0.0f;
	cudaEventElapsedTime(&ms, start, stop);
	cout << "Kernel time: " << ms << " ms\n";

//Sending Data From Device to Host.
	cudaMemcpy(out_h, out_d, size_out, cudaMemcpyDeviceToHost);

//deallocation of memory
	delete[] A_h;
	delete[] out_h;
	cudaFree(A_d);
	cudaFree(out_d);
	cudaEventDestroy(start);
	cudaEventDestroy(stop);
return 0;
}
