#include<iostream>
#include<cuda_runtime.h>
using namespace std;

__global__ void bluekernel(unsigned char* in, unsigned char* out, int width , int height){
	int col = blockIdx.x * blockDim.x + threadIdx.x;
	int row = blockIdx.y * blockDim.y + threadIdx.y;

	if(row >= height || col >= width) return ;

	int sum = 0, count = 0;

	for(int dr = -1; dr <=1 ; dr++){
		for(int dc = -1; dc <= 1; dc++){
			int nr = row + dr;
			int nc = col + dc;


			if(nr >= 0 && nc >=0 && nr < height && nc < width){
				sum += in[nr * width  + nc];
			count++;
			}
		}
	}

	out[row * width + col] = sum/count;
}

int main(){
	int height = 4;
	int width = 4;

	size_t size = height * width * sizeof(unsigned char);

// CPU memory allocation
	unsigned char in_h[16] = {
	    0,   0,   0,   0,
    	    0, 255,   0,   0,
            0,   0,   0,   0,
            0,   0,   0,   0
        };

	unsigned char out_h[16] = {0};

//GPU memory allocation
	unsigned char *in_d, *out_d;
	cudaMalloc(&in_d, size);
	cudaMalloc(&out_d, size);

//sending data from host to device
	cudaMemcpy(in_d, in_h, size, cudaMemcpyHostToDevice);

//kernel launch
        dim3 block(2,2);
        dim3 grid(2,2);
        bluekernel<<<grid,block>>>(in_d,out_d,height,width);

//sending data from device to host
        cudaMemcpy(out_h, out_d, size, cudaMemcpyDeviceToHost);

//output
	for (int r = 0; r < height; r++) {
    		for (int c = 0; c < width; c++) {
        		cout << (int)out_h[r * width + c] << " ";
    		}
    		cout << "\n";
	}
cudaFree(in_d);
cudaFree(out_d);
return 0;
}
