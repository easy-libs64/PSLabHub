#include <spu_intrinsics.h>
#include <spu_mfcio.h>
#include <string.h>
#include "DMA_protocol.h"
#include "vec_math.h"


#define TAG 1
#define STATUS_READY 1

#define MAX_OUT_SIZE 100
#define MAX_IN_SIZE 100
#define MAX_BUFFER_SIZE 100
#define MAX_W_ELEMENTS (MAX_IN_SIZE * MAX_OUT_SIZE)
#define MAX_b_ELEMENTS MAX_OUT_SIZE


static uint64_t IN_ModelHeader_ea;
static uint64_t IN_BatchPackHeader_ea;

static uint64_t ReadOnlyModel_ea;
static uint64_t LocalEditModel_ea;
static uint64_t LayerCount;
static float learningRate;

static uint64_t BatchPack_ea;
static uint64_t batchCount;

static uint32_t inputVec_size;
static uint32_t resultVec_size;


/*
typedef struct {
	uint32_t in_size;
	uint32_t out_size;
	uint16_t func_type;

} __attribute__((aligned(16))) CUR_ReadOnlyDataLayer;*/

static float  __attribute__((aligned(16))) W[MAX_W_ELEMENTS];
static float  __attribute__((aligned(16))) b[MAX_b_ELEMENTS];

static float __attribute__((aligned(16))) z[MAX_OUT_SIZE];
static float __attribute__((aligned(16))) bufferA1[MAX_BUFFER_SIZE];
static float __attribute__((aligned(16))) bufferA2[MAX_BUFFER_SIZE];

static float __attribute__((aligned(16))) bufferG1[MAX_BUFFER_SIZE];
static float __attribute__((aligned(16))) bufferG2[MAX_BUFFER_SIZE];

static float *a;
static float *a_prev;


static float *grad_a;
static float *grad_a_prev;

static float __attribute__((aligned(16))) delta[MAX_b_ELEMENTS];
static float __attribute__((aligned(16))) dW[MAX_W_ELEMENTS];
static float __attribute__((aligned(16))) db[MAX_b_ELEMENTS];

static float __attribute__((aligned(16))) inputVec[MAX_IN_SIZE];
static float __attribute__((aligned(16))) resultVec[MAX_OUT_SIZE];

uint64_t roundPad(uint32_t align, uint64_t bytes_count)
{
	if(bytes_count % align == 0) return bytes_count;

	uint32_t bytes_pad = align - bytes_count % align;
	bytes_count += bytes_pad;

	return bytes_count;
}

uint64_t readMailboxEA()
{
	uint64_t EA = 0;
	uint32_t EA_High = spu_readch(SPU_RdInMbox);
	uint32_t EA_Low = spu_readch(SPU_RdInMbox);
	EA = ((uint64_t)EA_High << 32) | EA_Low;
	return EA;
}

void mfc_get_WithWait(void* inData, uint64_t ea, uint64_t bytes_count, uint16_t tag)
{
	mfc_get(inData, ea, bytes_count, tag, 0,0);
	mfc_write_tag_mask(1<<tag);
	mfc_read_tag_status_all();  
}

void mfc_put_WithWait(void* outData, uint64_t ea, uint64_t bytes_count, uint16_t tag)
{
	mfc_put(outData, ea, bytes_count, tag, 0, 0);
	mfc_write_tag_mask(1<<tag);
	mfc_read_tag_status_all();  
}

int main()
{
	IN_ModelHeader_ea = readMailboxEA();
	IN_BatchPackHeader_ea = readMailboxEA();
	spu_writech(SPU_WrOutMbox, IN_BatchPackHeader_ea);

	SpuModelHeader Mheader;
	BatchPackTransferHeader Bheader;

	mfc_get_WithWait(&Mheader, IN_ModelHeader_ea, sizeof(SpuModelHeader), TAG);
	ReadOnlyModel_ea = Mheader.Model_Transfer_ea;
	LocalEditModel_ea = Mheader.local_edit_Transfer_ea;
	LayerCount = Mheader.Layer_count;
	learningRate = Mheader.learning_rate;
	
	ReadOnlyLayerTransfer Firstlayer;
	uint64_t FirstlayerEA = ReadOnlyModel_ea;
	mfc_get_WithWait(&Firstlayer, FirstlayerEA, sizeof(ReadOnlyLayerTransfer), TAG);

	ReadOnlyLayerTransfer Lastlayer;
	uint64_t LastlayerEA = ReadOnlyModel_ea + (LayerCount - 1) * sizeof(ReadOnlyLayerTransfer);
	mfc_get_WithWait(&Lastlayer, LastlayerEA, sizeof(ReadOnlyLayerTransfer), TAG);

	inputVec_size = Firstlayer.in_size;
	resultVec_size = Lastlayer.out_size;

	uint64_t curBatch_id = 0;
	while(1)
	{	
		spu_writech(SPU_WrOutMbox, curBatch_id);
		uint32_t start = spu_readch(SPU_RdInMbox);
		if(!start) break;
		
		mfc_get_WithWait(&Bheader, IN_BatchPackHeader_ea, sizeof(BatchPackTransferHeader), TAG);
		BatchPack_ea = Bheader.batchPackTransfer_ea;
		batchCount = Bheader.batchPackTransfer_count;


		for(uint64_t i = 0; i < batchCount; ++i)
		{
			BatchTransfer example;
			uint64_t offset = i * sizeof(BatchTransfer);
			uint64_t exampleEA = BatchPack_ea + offset;
			
			mfc_get_WithWait(&example, exampleEA, sizeof(BatchTransfer), TAG);
			uint64_t inputVec_ea = example.input_ea;
			uint64_t resultVec_ea = example.result_ea;
			uint32_t inputVec_bytes = roundPad(16, inputVec_size * sizeof(float));
			uint32_t resultVec_bytes = roundPad(16, resultVec_size * sizeof(float));

			mfc_get_WithWait(inputVec, inputVec_ea, inputVec_bytes, TAG);
			mfc_get_WithWait(resultVec, resultVec_ea, resultVec_bytes, TAG);

			///+++++++++++++++++++++++++++++normal++++++++++++++++++++++++++++++++++

			memcpy(bufferA1, inputVec, inputVec_bytes);
			a_prev = bufferA1;
			a = bufferA2;
			
			uint64_t layer_id;
			for(layer_id = 0; layer_id < LayerCount; ++layer_id)
			{
				ReadOnlyLayerTransfer layer;
				offset = layer_id * sizeof(ReadOnlyLayerTransfer);
				uint64_t layerEA = ReadOnlyModel_ea + offset;
				mfc_get_WithWait(&layer, layerEA, sizeof(ReadOnlyLayerTransfer), TAG);

				uint64_t W_bytes = roundPad(16, layer.in_size * layer.out_size * sizeof(float));
				uint64_t b_bytes = roundPad(16, layer.out_size * sizeof(float));

				mfc_get_WithWait(W, layer.W_ea, W_bytes, TAG);
				mfc_get_WithWait(b, layer.b_ea, b_bytes, TAG);
				
				///========================================
				/// computing z/W/b  => a = func(z)....

				//z = W * a_prev
				matrix_vec_multiply(W, a_prev, z, layer.in_size, layer.out_size, layer.in_size);

				// z += b => true z
				vec_add(z, b, z, layer.out_size);
				
				// a = Func(z)
				vec_multiply_func(z, layer.func_type, a, layer.out_size);
				///+++++++++++++++++++++++++++++normal++++++++++++++++++++++++++++++++++
				///========================================
				
				LocalEditLayerTransfer edit_layer;
				offset = layer_id * sizeof(LocalEditLayerTransfer);
				uint64_t edit_layerEA = LocalEditModel_ea + offset;
				mfc_get_WithWait(&edit_layer, edit_layerEA, sizeof(LocalEditLayerTransfer), TAG);
				
				uint64_t in_size_bytes = roundPad(16, layer.in_size * sizeof(float));
				uint64_t out_size_bytes = roundPad(16, layer.out_size * sizeof(float));
				
				mfc_put_WithWait(z, edit_layer.z_ea, out_size_bytes, TAG);
				mfc_put_WithWait(a, edit_layer.a_ea, out_size_bytes, TAG);
				mfc_put_WithWait(a_prev, edit_layer.a_prev_ea, in_size_bytes, TAG);
				
				float *temp = a_prev;
				a_prev = a;
				a = temp;//swapping

			}
		
			grad_a = bufferG1;
			grad_a_prev = bufferG2;
			///================================================
			/// error finding
			vec_sub(a_prev, resultVec, grad_a, resultVec_size);
			///+++++++++++++++++++++++++++++normal++++++++++++++++++++++++++++++++++
			///================================================

		
			for(layer_id = LayerCount - 1; layer_id > 0; --layer_id)
			{
				ReadOnlyLayerTransfer layer;
				offset = layer_id * sizeof(ReadOnlyLayerTransfer);
				uint64_t layerEA = ReadOnlyModel_ea + offset;
				mfc_get_WithWait(&layer, layerEA, sizeof(ReadOnlyLayerTransfer), TAG);

				uint64_t W_bytes = roundPad(16, layer.in_size * layer.out_size * sizeof(float));
				uint64_t b_bytes = roundPad(16, layer.out_size * sizeof(float));

				mfc_get_WithWait(W, layer.W_ea, W_bytes, TAG);
				mfc_get_WithWait(b, layer.b_ea, b_bytes, TAG);

				LocalEditLayerTransfer edit_layer;
				offset = layer_id * sizeof(LocalEditLayerTransfer);
				uint64_t edit_layerEA = LocalEditModel_ea + offset;
				mfc_get_WithWait(&edit_layer, edit_layerEA, sizeof(LocalEditLayerTransfer), TAG);

				uint64_t in_size_bytes = roundPad(16, layer.in_size * sizeof(float));
				uint64_t out_size_bytes = roundPad(16, layer.out_size * sizeof(float));

				mfc_get_WithWait(z, edit_layer.z_ea, out_size_bytes, TAG);
				mfc_get_WithWait(a, edit_layer.a_ea, out_size_bytes, TAG);
				mfc_get_WithWait(a_prev, edit_layer.a_prev_ea, in_size_bytes, TAG);


				///========================================
				/// computing.... + accumulating dw db
				
				/// z = dfunc(z)
				vec_multiply_dfunc(z, layer.func_type, z, layer.out_size);

				/// delta = grad_a * dfunc(z)
				vec_multiply(grad_a, z, delta, layer.out_size);
				///+++++++++++++++++++++++++++++normal++++++++++++++++++++++++++++++++++

				mfc_get_WithWait(dW, edit_layer.dW_ea, W_bytes, TAG);
				mfc_get_WithWait(db, edit_layer.db_ea, b_bytes, TAG);
				

				/// db
				vec_add(db, delta, db, layer.out_size);

				/// dw += delta * a_prev^t
				vec_outer_multiply_accum(delta, a_prev, dW, 
										 layer.in_size, layer.out_size,
										 layer.out_size, layer.in_size);

				/// grad_a_prev = W^t * delta
				matrix_T_vec_multiply(W, delta, grad_a_prev, 
									  layer.in_size, layer.out_size,
									  layer.in_size);

				///+++++++++++++++++++++++++++++normal++++++++++++++++++++++++++++++++++
				///========================================

				mfc_put_WithWait(dW, edit_layer.dW_ea, W_bytes, TAG);
				mfc_put_WithWait(db, edit_layer.db_ea, b_bytes, TAG);
				mfc_put_WithWait(grad_a_prev, edit_layer.grad_a_prev_ea, in_size_bytes, TAG);

				float *temp = grad_a_prev;
				grad_a_prev = grad_a;
				grad_a = temp;//swapping
			}

			ReadOnlyLayerTransfer layer;
			offset = layer_id * sizeof(ReadOnlyLayerTransfer);
			uint64_t layerEA = ReadOnlyModel_ea + offset;
			mfc_get_WithWait(&layer, layerEA, sizeof(ReadOnlyLayerTransfer), TAG);

			uint64_t W_bytes = roundPad(16, layer.in_size * layer.out_size * sizeof(float));
			uint64_t b_bytes = roundPad(16, layer.out_size * sizeof(float));

			mfc_get_WithWait(W, layer.W_ea, W_bytes, TAG);
			mfc_get_WithWait(b, layer.b_ea, b_bytes, TAG);

			LocalEditLayerTransfer edit_layer;
			offset = layer_id * sizeof(LocalEditLayerTransfer);
			uint64_t edit_layerEA = LocalEditModel_ea + offset;
			mfc_get_WithWait(&edit_layer, edit_layerEA, sizeof(LocalEditLayerTransfer), TAG);

			uint64_t in_size_bytes = roundPad(16, layer.in_size * sizeof(float));
			uint64_t out_size_bytes = roundPad(16, layer.out_size * sizeof(float));

			mfc_get_WithWait(z, edit_layer.z_ea, out_size_bytes, TAG);
			mfc_get_WithWait(a, edit_layer.a_ea, out_size_bytes, TAG);
			mfc_get_WithWait(a_prev, edit_layer.a_prev_ea, in_size_bytes, TAG);
			///+++++++++++++++++++++++++++++normal++++++++++++++++++++++++++++++++++

			///========================================
			/// computing.... for 0 layer!

			/// z = dfunc(z)
				vec_multiply_dfunc(z, layer.func_type, z, layer.out_size);
				
				/// delta = grad_a * dfunc(z)
				vec_multiply(grad_a, z, delta, layer.out_size);
				
				mfc_get_WithWait(dW, edit_layer.dW_ea, W_bytes, TAG);
				mfc_get_WithWait(db, edit_layer.db_ea, b_bytes, TAG);
				
				/// db
				vec_add(db, delta, db, layer.out_size);
				///+++++++++++++++++++++++++++++normal++++++++++++++++++++++++++++++++++

				/// dw += delta * a_prev^t
				vec_outer_multiply_accum(delta, a_prev, dW, 
										 layer.in_size, layer.out_size,
										 layer.out_size, layer.in_size);

			///========================================
			
			mfc_put_WithWait(dW, edit_layer.dW_ea, W_bytes, TAG);
			mfc_put_WithWait(db, edit_layer.db_ea, b_bytes, TAG);
			
			/// urolling the for cycle without if( layer_id ==0 ) check
			curBatch_id += 1;
		}
		

	}

	spu_writech(SPU_WrOutMbox, curBatch_id);

	
	spu_thread_exit(0);
}