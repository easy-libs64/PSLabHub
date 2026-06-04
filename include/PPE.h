#ifndef PPE_H
#define PPE_H
#include <malloc.h>

#define DEFINE_INIT_SPU_MODEL_HEADER(spu_id)\
void initSpu_##spu_id##_ModelHeader()\
{\
	spu_##spu_id##_modelHeader.Model_Transfer_ea       = (u64)ModelTransfer;\
	spu_##spu_id##_modelHeader.Layer_count             =      LayerCount;\
	spu_##spu_id##_modelHeader.local_edit_Transfer_ea  = (u64)spu_##spu_id##_outTransfer;\
	spu_##spu_id##_modelHeader.learning_rate           =      LearningRate;\
}

#define DEFINE_INIT_SPU_BATCH_PACK_TRANSFER_HEADER(spu_id)\
void initSpu_##spu_id##_BatchPackHeader()\
{\
    spu_##spu_id##_BatchPackHeader.batchPackTransfer_ea    = (u64)spu_##spu_id##_batchPackTransfer;\
	spu_##spu_id##_BatchPackHeader.batchPackTransfer_count =      BatchCount_spu_##spu_id;\
}

#define DEFINE_INIT_SPU_OUT_TRANSFER(spu_id) \
void initSpu_##spu_id##_outTransfer() \
{ \
    u64 out_Tr_bytes_count = sizeof(LocalEditLayerTransfer) * LayerCount; \
    spu_##spu_id##_outTransfer = (LocalEditLayerTransfer*)allocPadAlign(16, out_Tr_bytes_count); \
    for(u64 i = 0; i < LayerCount; ++i) \
    { \
        spu_##spu_id##_outTransfer[i].z_ea           = (u64)spu_##spu_id##_out[i].z; \
        spu_##spu_id##_outTransfer[i].a_ea           = (u64)spu_##spu_id##_out[i].a; \
        spu_##spu_id##_outTransfer[i].a_prev_ea      = (u64)spu_##spu_id##_out[i].a_prev; \
		spu_##spu_id##_outTransfer[i].grad_a_ea      = (u64)spu_##spu_id##_out[i].grad_a; \
        spu_##spu_id##_outTransfer[i].grad_a_prev_ea = (u64)spu_##spu_id##_out[i].grad_a_prev; \
        spu_##spu_id##_outTransfer[i].dW_ea          = (u64)spu_##spu_id##_out[i].dW; \
        spu_##spu_id##_outTransfer[i].db_ea          = (u64)spu_##spu_id##_out[i].db; \
    } \
}

#define DEFINE_INIT_SPU_BATCH_PACK_TRANSFER(spu_id) \
void initSpu_##spu_id##_batchPackTransfer() \
{ \
	u64 B_Tr_bytes_count = sizeof(BatchTransfer) * BatchCount_spu_##spu_id; \
	spu_##spu_id##_batchPackTransfer = (BatchTransfer*)allocPadAlign(16, B_Tr_bytes_count); \
	for(u64 i = 0; i < BatchCount_spu_##spu_id; ++i) \
	{ \
		spu_##spu_id##_batchPackTransfer[i].input_ea = (u64)spu_##spu_id##_batchPack[i].input; \
		spu_##spu_id##_batchPackTransfer[i].result_ea = (u64)spu_##spu_id##_batchPack[i].result; \
	} \
}




#define DEFINE_SEND_SPU_MODEL_HEADER(spu_id) \
void sendSpu_##spu_id##_ModelHeader()\
{\
    u64 EA = (u64)&spu_##spu_id##_modelHeader;\
	u32 EA_High = EA >> 32;\
    u32 EA_Low  = EA;\
	sysSpuRawWriteProblemStorage(spu_id, SPU_In_MBox, EA_High);\
    sysSpuRawWriteProblemStorage(spu_id, SPU_In_MBox, EA_Low);\
}

#define DEFINE_SEND_SPU_BATCH_PACK_TRANSFER_HEADER(spu_id) \
void sendSpu_##spu_id##_BatchPackTransferHeader()\
{\
	u64 EA = (u64)&spu_##spu_id##_BatchPackHeader;\
	u32 EA_High = EA >> 32;\
    u32 EA_Low  = EA;\
	sysSpuRawWriteProblemStorage(spu_id, SPU_In_MBox, EA_High);\
    sysSpuRawWriteProblemStorage(spu_id, SPU_In_MBox, EA_Low);\
}

void* allocPadAlign(u32 align, u64 bytes_count)
{
	if(bytes_count % align == 0) return memalign(align, bytes_count);

	u32 bytes_pad = align - bytes_count % align;

	return memalign(align, bytes_count + bytes_pad);
}


#endif