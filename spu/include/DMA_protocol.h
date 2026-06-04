#ifndef DMA_PROTOCOL_H
#define DMA_PROTOCOL_H

#define u64 uint64_t
#define u32 uint32_t
#define u16 uint16_t
#define u8 uint8_t
#define f32 float


///SPU_TRANSFER - defines only ones because contains only consts lik in_size/out_size or contains only
/// memory addresses - ea wont be changed during learning  cycle
typedef struct{
	u64 Model_Transfer_ea;
	u64 Layer_count;
	u64 local_edit_Transfer_ea;  //len = count of layers!
	f32 learning_rate;

	u8 padding[4];
} __attribute__((aligned(16))) SpuModelHeader;

typedef struct {
	u32 in_size;
	u32 out_size;

	u64 W_ea;
	u64 b_ea;

	u16 func_type;

	u8 padding[6];
} __attribute__((aligned(16))) ReadOnlyLayerTransfer;

typedef struct{
	u64 z_ea;
	u64 a_ea;
	u64 a_prev_ea;

	u64 grad_a_ea;
	u64 grad_a_prev_ea;
	u64 dW_ea;
	u64 db_ea;

	u8 padding[8];
}  __attribute__((aligned(16))) LocalEditLayerTransfer;


typedef struct {
	u64 input_ea; //in size of the first layer
	u64 result_ea; //out size of the last layer
} __attribute__((aligned(16))) BatchTransfer;

typedef struct {
	u64 batchPackTransfer_ea;
	u64 batchPackTransfer_count;
} __attribute__((aligned(16))) BatchPackTransferHeader;


#endif