#include<iostream>
#include <cuda_runtime.h>
using namespace std;

__global__ void VecAdd(float*A, float*B, float*C, int n){

	int i = blockIdx.x * blockDim.x + threadIdx.x;

	if(i < n){
	  C[i] = A[i] + B[i];
	}
}
int main(){
   int n = 100000;
   size_t bytes = n * sizeof(float);
// cpu memory initialization
   float* A_h = new float[n];
   float* B_h = new float[n];
   float* C_h = new float[n];
   float* ref_h = new float[n];
//gpu memory initialization
   float *A_d, *B_d, *C_d;
   cudaMalloc(&A_d, bytes);
   cudaMalloc(&B_d, bytes);
   cudaMalloc(&C_d, bytes);
// sequential check
   for(int i = 0 ; i < n; i++){
	A_h[i] = i;
	B_h[i] = i*2;
	ref_h[i] = A_h[i] + B_h[i];
}

cudaMemcpy(A_d, A_h, bytes, cudaMemcpyHostToDevice);
cudaMemcpy(B_d, B_h, bytes, cudaMemcpyHostToDevice);

int threads  = 256;
int blocks = (n + threads -1)/threads;

//kernel launch
VecAdd<<<blocks, threads>>>(A_d, B_d, C_d, n);

cudaMemcpy(C_h, C_d, bytes, cudaMemcpyDeviceToHost);

bool passed = true;
for(int i = 0; i < n; i++){
	if(C_h[i] != ref_h[i]){
		passed = false;
		break;
           }
}

if(passed) cout << "Check Passed\n";

cudaFree(A_d);
cudaFree(B_d);
cudaFree(C_d);

delete[] A_h;
delete[] B_h;
delete[] C_h;
delete[] ref_h;

return 0;
}
