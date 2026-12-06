%%writefile test.cu
#include <stdio.h>
#include "CU.h"


__global__ void p()
{
  printf("%u %u\n", blockIdx.x, threadIdx.x);
}

int main(int argc, char** argv)
{
  int numBlocks = 1;
  int numThreads = 2;

  dim3 dimGrid(numBlocks);
  dim3 dimBlock(numThreads);

  printf("start\n");
  p<<<dimGrid, dimBlock>>>();
  CU(cudaDeviceSynchronize());
  printf("stop \n");

}