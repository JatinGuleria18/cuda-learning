#include<iostream>
using namespace std;

int main()
{
	int  x = 2, y = 2;
	int * mat_1 = new int[x*x];
	int * mat_2 = new int[y*y];

	int * mat_3 = new int[x*y];

	int val_1 = 1;
	for(int row = 0; row < x; row++){
		for(int col = 0; col < x; col++){
			mat_1[row * x + col] = val_1++;
		}
	}

	int val_2 = 5;
	for(int row = 0; row < y; row++){
		for(int col = 0; col < y; col++){
			mat_2[row * y + col] = val_2++;
		}
	}


	for(int row = 0; row < x; row++){
		for(int col = 0; col < y; col++){
			int sum = 0;
			for(int k = 0; k < x; k++){
				sum += mat_1[row * x + k] * mat_2[k * y + col];
			}
		mat_3[row * y + col] = sum;
		}
	}

	for(int row = 0; row < x; row++){
		for(int col = 0; col < y; col++){
			cout << mat_3[row * y + col] << endl;
		}
	}

	delete[] mat_1;
	delete[] mat_2;
	delete[] mat_3;
return 0;
}
