#include "printF.h"
#include "PPE.h"
#include "DMA_protocol.h"
#include <ppu-types.h>
#include <ya2d/ya2d.h>
#include <time.h>
#include <stdlib.h> 
#include <sys/time.h>

#include <stdlib.h>
#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

#include <sys/spu.h>
#include <malloc.h>

#include "spu_bin.h"

#define SPU_THREADS 5
#define LS_OFFSET 0x1E000
#define WHITE (255 << 24) | (255 << 16) | (255 << 8) | 255
#define BLACK 0

#define PATH "/dev_hdd0/game/NP0FSTEST/test.bin" 

///PPE_ONLY
typedef struct {
	u32 in_size;
	u32 out_size;

	f32 *W;  //memalign!!!
	f32 *b;  //memalign!!!

	u16 func_type;

} ReadOnlyLayer;

typedef struct {
	f32 *z; // [out_size] activation param      //memalign!!!
	f32 *a; // [out_size] activation result
	f32 *a_prev; // [in_size]
	
	f32 *grad_a; // [out_size]
	f32 *grad_a_prev; // [in_size]
	f32 *dW; // [out_size * in_size]
	f32 *db; // [out_size]
} LocalEditLayer; 

typedef struct {
	f32 *input; //memalign!!!
	f32 *result;//memalign!!!
} Batch; 


s32 fd;

///PPE RAM data - not aligned!
static ReadOnlyLayer* Model;
static LocalEditLayer* spu_0_out;
static LocalEditLayer* spu_1_out;
static LocalEditLayer* spu_2_out;
static LocalEditLayer* spu_3_out;
static LocalEditLayer* spu_4_out;

static u64 LayerCount;
static f32 LearningRate;

static Batch* spu_0_batchPack;
static Batch* spu_1_batchPack;
static Batch* spu_2_batchPack;
static Batch* spu_3_batchPack;
static Batch* spu_4_batchPack;

static u64 BatchCount_spu_0;
static u64 BatchCount_spu_1;
static u64 BatchCount_spu_2;
static u64 BatchCount_spu_3;
static u64 BatchCount_spu_4;



///SPU Transfer data - aligned and send through DMA
static ReadOnlyLayerTransfer* ModelTransfer; ///memalign
static SpuModelHeader spu_0_modelHeader;
static SpuModelHeader spu_1_modelHeader;
static SpuModelHeader spu_2_modelHeader;
static SpuModelHeader spu_3_modelHeader;
static SpuModelHeader spu_4_modelHeader;

static LocalEditLayerTransfer* spu_0_outTransfer; ///memalign
static LocalEditLayerTransfer* spu_1_outTransfer; ///memalign
static LocalEditLayerTransfer* spu_2_outTransfer; ///memalign
static LocalEditLayerTransfer* spu_3_outTransfer; ///memalign
static LocalEditLayerTransfer* spu_4_outTransfer; ///memalign

static BatchTransfer* spu_0_batchPackTransfer; ///memalign
static BatchPackTransferHeader spu_0_BatchPackHeader;

static BatchTransfer* spu_1_batchPackTransfer; ///memalign
static BatchPackTransferHeader spu_1_BatchPackHeader;

static BatchTransfer* spu_2_batchPackTransfer; ///memalign
static BatchPackTransferHeader spu_2_BatchPackHeader;

static BatchTransfer* spu_3_batchPackTransfer; ///memalign
static BatchPackTransferHeader spu_3_BatchPackHeader;

static BatchTransfer* spu_4_batchPackTransfer; ///memalign
static BatchPackTransferHeader spu_4_BatchPackHeader;

///offset in batch and Model will be localy stored in spu memory by sizeof(struct)





///SPU MODEL 
void initModelTransfer()
{
	u64 M_Tr_bytes_count = sizeof(ReadOnlyLayerTransfer) * LayerCount;
	ModelTransfer = (ReadOnlyLayerTransfer*)allocPadAlign(16, M_Tr_bytes_count);
	for(u64 i = 0; i < LayerCount; ++i)
	{
		ModelTransfer[i].in_size = Model[i].in_size;
		ModelTransfer[i].out_size = Model[i].out_size;

		ModelTransfer[i].W_ea = (u64)Model[i].W;
		ModelTransfer[i].b_ea = (u64)Model[i].b;

		ModelTransfer[i].func_type = Model[i].func_type;
	}
}

///SPU MODEL HEADER
DEFINE_INIT_SPU_MODEL_HEADER(0)
DEFINE_INIT_SPU_MODEL_HEADER(1)
DEFINE_INIT_SPU_MODEL_HEADER(2)
DEFINE_INIT_SPU_MODEL_HEADER(3)
DEFINE_INIT_SPU_MODEL_HEADER(4)

///SPU BATCH PACK HEADER
DEFINE_INIT_SPU_BATCH_PACK_TRANSFER_HEADER(0)
DEFINE_INIT_SPU_BATCH_PACK_TRANSFER_HEADER(1)
DEFINE_INIT_SPU_BATCH_PACK_TRANSFER_HEADER(2)
DEFINE_INIT_SPU_BATCH_PACK_TRANSFER_HEADER(3)
DEFINE_INIT_SPU_BATCH_PACK_TRANSFER_HEADER(4)

///SPU LOCAL EDIT
DEFINE_INIT_SPU_OUT_TRANSFER(0)
DEFINE_INIT_SPU_OUT_TRANSFER(1)
DEFINE_INIT_SPU_OUT_TRANSFER(2)
DEFINE_INIT_SPU_OUT_TRANSFER(3)
DEFINE_INIT_SPU_OUT_TRANSFER(4)

///SPU BATCH PACK
DEFINE_INIT_SPU_BATCH_PACK_TRANSFER(0)
DEFINE_INIT_SPU_BATCH_PACK_TRANSFER(1)
DEFINE_INIT_SPU_BATCH_PACK_TRANSFER(2)
DEFINE_INIT_SPU_BATCH_PACK_TRANSFER(3)
DEFINE_INIT_SPU_BATCH_PACK_TRANSFER(4)




///SPU SEND MODEL
DEFINE_SEND_SPU_MODEL_HEADER(0)
DEFINE_SEND_SPU_MODEL_HEADER(1)
DEFINE_SEND_SPU_MODEL_HEADER(2)
DEFINE_SEND_SPU_MODEL_HEADER(3)
DEFINE_SEND_SPU_MODEL_HEADER(4)

///SPU SEND BATCH
DEFINE_SEND_SPU_BATCH_PACK_TRANSFER_HEADER(0)
DEFINE_SEND_SPU_BATCH_PACK_TRANSFER_HEADER(1)
DEFINE_SEND_SPU_BATCH_PACK_TRANSFER_HEADER(2)
DEFINE_SEND_SPU_BATCH_PACK_TRANSFER_HEADER(3)
DEFINE_SEND_SPU_BATCH_PACK_TRANSFER_HEADER(4)





////=======================================================================================////
void INIT(){
	ya2d_init();
	ya2d_texturePointer = (u32*) init_ttf_table((u16*) ya2d_texturePointer);
	Console_INIT();
}
void PrepareScreen(){
	ya2d_screenClear();
	ya2d_screenBeginDrawing();
	ya2d_controlsRead();
}
int EndScreen(){
	ya2d_screenFlip();
	return ya2d_paddata[0].BTN_START;
}

void SpuINIT(sysSpuImage* image){
	sysSpuInitialize(6,5);
	sysSpuImageImport(image,spu_bin,SPU_IMAGE_PROTECT);
}

void SpuCreate(u32 *spu_id, sysSpuImage *image){
	sysSpuRawCreate(spu_id,NULL); // NULL = sys_raw_spu_attribute_t *attr = 160 syscall
	sysSpuRawImageLoad(*spu_id,image);
}



void zero_array(f32* array, uint64_t len)
{
    for(uint64_t i=0; i<len; ++i) array[i] = 0;
}



float get_time_ms() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1000.0 + (double)tv.tv_usec / 1000.0;
}
float rand_float(float range) {
    return ((float)rand() / RAND_MAX) * 2.0f * range - range;
}

void create_synthetic_model(
    int layer_count,
    int* in_sizes,      // массив длиной layer_count (вход каждого слоя)
    int* out_sizes,     // массив длиной layer_count (выход каждого слоя)
    int batch_size,
    float learning_rate,
    ReadOnlyLayer** model,         // будет выделено
    LocalEditLayer** spu_out,      // будет выделено
    Batch** batch_pack,            // будет выделено
    int* actual_batch_count
) {
    *actual_batch_count = batch_size;
    
    // Выделяем массивы слоёв
    *model = (ReadOnlyLayer*)malloc(sizeof(ReadOnlyLayer) * layer_count);
    *spu_out = (LocalEditLayer*)malloc(sizeof(LocalEditLayer) * layer_count);
    *batch_pack = (Batch*)malloc(sizeof(Batch) * batch_size);
    
    // Заполняем модель
    for (int l = 0; l < layer_count; ++l) {
        int in = in_sizes[l];
        int out = out_sizes[l];
        
        (*model)[l].in_size = in;
        (*model)[l].out_size = out;
        (*model)[l].func_type = 1; // ReLU, можно изменить
        
        int w_count = in * out;
        (*model)[l].W = (f32*)allocPadAlign(16, w_count * sizeof(f32));
        (*model)[l].b = (f32*)allocPadAlign(16, out * sizeof(f32));
        
        // Инициализация весов и смещений случайными числами (например, диапазон -1..1)
        for (int i = 0; i < w_count; ++i) {
            (*model)[l].W[i] = rand_float(1.0f);
        }
        for (int i = 0; i < out; ++i) {
            (*model)[l].b[i] = rand_float(0.5f);
        }
        
        // Выделяем буферы для edit-области (здесь будут сохраняться промежуточные значения и градиенты)
        (*spu_out)[l].z = (f32*)allocPadAlign(16, out * sizeof(f32));
        (*spu_out)[l].a = (f32*)allocPadAlign(16, out * sizeof(f32));
        (*spu_out)[l].a_prev = (f32*)allocPadAlign(16, in * sizeof(f32));
        (*spu_out)[l].grad_a = (f32*)allocPadAlign(16, out * sizeof(f32));
        (*spu_out)[l].grad_a_prev = (f32*)allocPadAlign(16, in * sizeof(f32));
        (*spu_out)[l].dW = (f32*)allocPadAlign(16, w_count * sizeof(f32));
        (*spu_out)[l].db = (f32*)allocPadAlign(16, out * sizeof(f32));
        
        // Обнуляем все edit-буферы (важно для первых батчей)
        zero_array((*spu_out)[l].z, out);
        zero_array((*spu_out)[l].a, out);
        zero_array((*spu_out)[l].a_prev, in);
        zero_array((*spu_out)[l].grad_a, out);
        zero_array((*spu_out)[l].grad_a_prev, in);
        zero_array((*spu_out)[l].dW, w_count);
        zero_array((*spu_out)[l].db, out);
    }
    
    // Заполняем батч (вход сети = размер первого слоя, выход сети = размер последнего слоя)
    int input_size = in_sizes[0];
    int output_size = out_sizes[layer_count - 1];
    
    for (int b = 0; b < batch_size; ++b) {
        (*batch_pack)[b].input = (f32*)allocPadAlign(16, input_size * sizeof(f32));
        (*batch_pack)[b].result = (f32*)allocPadAlign(16, output_size * sizeof(f32));
        
        // Случайные входы и целевые выходы
        for (int i = 0; i < input_size; ++i) {
            (*batch_pack)[b].input[i] = rand_float(10.0f); // диапазон, например, [-10..10]
        }
        for (int o = 0; o < output_size; ++o) {
            (*batch_pack)[b].result[o] = rand_float(10.0f);
        }
    }
}
void free_synthetic_model(int layer_count, ReadOnlyLayer* model, LocalEditLayer* spu_out, int batch_size, Batch* batch_pack) {
    for (int l = 0; l < layer_count; ++l) {
        free(model[l].W);
        free(model[l].b);
        free(spu_out[l].z);
        free(spu_out[l].a);
        free(spu_out[l].a_prev);
        free(spu_out[l].grad_a);
        free(spu_out[l].grad_a_prev);
        free(spu_out[l].dW);
        free(spu_out[l].db);
    }
    free(model);
    free(spu_out);
    
    for (int b = 0; b < batch_size; ++b) {
        free(batch_pack[b].input);
        free(batch_pack[b].result);
    }
    free(batch_pack);
}
void runHardTest()
{
    //Console_print("Start 2-Layer Composite Test... ");

    // 1. Конфигурируем двухслойную сеть
    LayerCount = 4;                       // количество слоёв
    int in_sizes[] = {32, 32, 32, 32};     // вход каждого слоя
    int out_sizes[] = {32, 32, 32, 64};    // выход каждого слоя
    BatchCount_spu_0 = 10;                       // батч
    int iterations = 10;                     // сколько раз отправить батч на SPU

    LearningRate = 0.01f;
    int actual_batch_count;

    create_synthetic_model(LayerCount, in_sizes, out_sizes, BatchCount_spu_0, LearningRate,
                           &Model, &spu_0_out, &spu_0_batchPack, &actual_batch_count);


    // 5. Запуск кодогенерации макросов линеаризации
    initModelTransfer();
    initSpu_0_outTransfer();
    initSpu_0_batchPackTransfer();

    initSpu_0_ModelHeader();
    initSpu_0_BatchPackHeader();

    // 6. Запуск ядра SPU 0
    u32 spu_id = 0;
    sysSpuImage image;
    sysSpuInitialize(6, 5);
    sysSpuImageImport(&image, spu_bin, SPU_IMAGE_PROTECT);
    sysSpuRawCreate(&spu_id, NULL);
    sysSpuRawImageLoad(spu_id, &image);
    sysSpuRawWriteProblemStorage(spu_id, SPU_RunCtrl, 1);

    // 7. Отправляем 2 заглавных адреса
    sendSpu_0_ModelHeader();
    sendSpu_0_BatchPackTransferHeader();
    // 8. Ждем ответа от SPU чтобы не перегрузить лимит mailbox в 4 слова
    while (!(sysSpuRawReadProblemStorage(spu_id, SPU_MBox_Status) & 1));
    sysSpuRawReadProblemStorage(spu_id, SPU_Out_MBox); // reading flags
    //Console_IntPrint("ready ", 6, spu_status);
    double start_time = get_time_ms();

    u32 spu_status;
    for (int iter = 0; iter < iterations; ++iter) {

        // 8. Ждем ответа от SPU
        while (!sysSpuRawReadProblemStorage(spu_id, SPU_MBox_Status) & 1);
        spu_status = sysSpuRawReadProblemStorage(spu_id, SPU_Out_MBox);
        sysSpuRawWriteProblemStorage(spu_id, SPU_In_MBox, 1);/// start computing batch

        // Перед каждым батчем ОБНУЛЯЕМ градиенты в edit-области (spu_out)
        for (int l = 0; l < LayerCount; ++l) {
            int w_count = in_sizes[l] * out_sizes[l];
            zero_array(spu_0_out[l].dW, w_count);
            zero_array(spu_0_out[l].db, out_sizes[l]);
            // Примечание: a, z, grad_a и т.д. не нужно обнулять, они будут перезаписаны
        }
    }
    u32 spu_status2 = sysSpuRawReadProblemStorage(spu_id, SPU_Out_MBox);
    Console_IntPrint("got ", 4, spu_status2);
    double end_time = get_time_ms();
    double total_ms = end_time - start_time;
    double avg_ms_per_batch = total_ms / iterations;

    /*Console_print("===TIME===");
    Console_IntPrint("all ", 4, (int)total_ms);
    Console_IntPrint("avarage ", 8, (int)avg_ms_per_batch);
    Console_IntPrint("old ", 4, (int)start_time);
    Console_IntPrint("cur ", 4, (int)end_time);*/

}
void runTestTransfer()
{
	//Console_print("Start 2-Layer Composite Test... ");

    // 1. Конфигурируем двухслойную сеть
    LayerCount = 2;
    LearningRate = 0.01f;
    BatchCount_spu_0 = 2; // Батч из 2 примеров

    // Выделяем память под массивы слоев на PPE
    Model = (ReadOnlyLayer*)malloc(sizeof(ReadOnlyLayer) * LayerCount);
    spu_0_out = (LocalEditLayer*)malloc(sizeof(LocalEditLayer) * LayerCount);
    spu_0_batchPack = (Batch*)malloc(sizeof(Batch) * BatchCount_spu_0);

    // ========================================================================
    // 2. ЗАПОЛНЯЕМ МОДЕЛЬ (READ-ONLY)
    // ========================================================================
    // Слой 0: Матрица 2x3 (6 весов, 2 смещения)
    Model[0].in_size = 3;
    Model[0].out_size = 2;
    Model[0].func_type = 1;
    Model[0].W = (f32*)allocPadAlign(16, 6 * sizeof(f32));
    Model[0].b = (f32*)allocPadAlign(16, 2 * sizeof(f32));
    for(int i=0; i<6; ++i) Model[0].W[i] = (f32)(i + 1); // 1, 2, 3, 4, 5, 6
    Model[0].b[0] = 10.0f; Model[0].b[1] = 20.0f;

    // Слой 1: Матрица 1x2 (2 веса, 1 смещение)
    Model[1].in_size = 2;
    Model[1].out_size = 1;
    Model[1].func_type = 1;/// relu
    Model[1].W = (f32*)allocPadAlign(16, 2 * sizeof(f32));
    Model[1].b = (f32*)allocPadAlign(16, 1 * sizeof(f32));
    Model[1].W[0] = 7.0f; Model[1].W[1] = 8.0f;
    Model[1].b[0] = 30.0f;

    // ========================================================================
    // 3. ЗАПОЛНЯЕМ БЛОКНОТЫ (WRITE-ONLY) + ПЕРЕКРЕСТНОЕ СВЯЗЫВАНИЕ
    // ========================================================================
    // Слой 0
    spu_0_out[0].z = (f32*)allocPadAlign(16, 2 * sizeof(f32));
    spu_0_out[0].a = (f32*)allocPadAlign(16, 2 * sizeof(f32));
    spu_0_out[0].a_prev = (f32*)allocPadAlign(16, 3 * sizeof(f32)); // Вход всей сети
    spu_0_out[0].grad_a = (f32*)allocPadAlign(16, 2 * sizeof(f32));
    spu_0_out[0].grad_a_prev = (f32*)allocPadAlign(16, 3 * sizeof(f32));
    spu_0_out[0].dW = (f32*)allocPadAlign(16, 6 * sizeof(f32));
    spu_0_out[0].db = (f32*)allocPadAlign(16, 2 * sizeof(f32));

    // Слой 1
    spu_0_out[1].z = (f32*)allocPadAlign(16, 1 * sizeof(f32));
    spu_0_out[1].a = (f32*)allocPadAlign(16, 1 * sizeof(f32)); // Выход всей сети
    spu_0_out[1].a_prev = (f32*)allocPadAlign(16, 2 * sizeof(f32));
    spu_0_out[1].grad_a = (f32*)allocPadAlign(16, 1 * sizeof(f32));
    spu_0_out[1].grad_a_prev = (f32*)allocPadAlign(16, 2 * sizeof(f32));
    spu_0_out[1].dW = (f32*)allocPadAlign(16, 2 * sizeof(f32));
    spu_0_out[1].db = (f32*)allocPadAlign(16, 1 * sizeof(f32));

    zero_array(spu_0_out[0].z, 2);
    zero_array(spu_0_out[0].a, 2);
    zero_array(spu_0_out[0].a_prev, 3);
    zero_array(spu_0_out[0].grad_a, 2);
    zero_array(spu_0_out[0].grad_a_prev, 3);
    zero_array(spu_0_out[0].dW, 6);
    zero_array(spu_0_out[0].db, 2);

    zero_array(spu_0_out[1].z, 1);
    zero_array(spu_0_out[1].a, 1);
    zero_array(spu_0_out[1].a_prev, 2);
    zero_array(spu_0_out[1].grad_a, 1);
    zero_array(spu_0_out[1].grad_a_prev, 2);
    zero_array(spu_0_out[1].dW, 2);
    zero_array(spu_0_out[1].db, 1);

    // ========================================================================
    // 4. ЗАПОЛНЯЕМ БАТЧ (Вход = 3 элемента, Выход сети = 1 элемент)
    // ========================================================================
    for(int b=0; b < BatchCount_spu_0; ++b) {
        spu_0_batchPack[b].input = (f32*)allocPadAlign(16, 3 * sizeof(f32));
        spu_0_batchPack[b].result = (f32*)allocPadAlign(16, 1 * sizeof(f32));
        
        for(int i=0; i<3; ++i) spu_0_batchPack[b].input[i] = (f32)(b * 100 + 100 + i);
        spu_0_batchPack[b].result[0] = 99.0f; // Одно результирующее экономическое число
    }

    // 5. Запуск кодогенерации макросов линеаризации
    initModelTransfer();
    initSpu_0_outTransfer();
    initSpu_0_batchPackTransfer();

    initSpu_0_ModelHeader();
    initSpu_0_BatchPackHeader();

    // 6. Запуск ядра SPU 0
    u32 spu_id = 0;
    sysSpuImage image;
    sysSpuInitialize(6, 5);
    sysSpuImageImport(&image, spu_bin, SPU_IMAGE_PROTECT);
    sysSpuRawCreate(&spu_id, NULL);
    sysSpuRawImageLoad(spu_id, &image);
    sysSpuRawWriteProblemStorage(spu_id, SPU_RunCtrl, 1);

    // 7. Отправляем 2 заглавных адреса
    sendSpu_0_ModelHeader();
    sendSpu_0_BatchPackTransferHeader();
    // 8. Ждем ответа от SPU чтобы не перегрузить лимит mailbox в 4 слова
    while (!(sysSpuRawReadProblemStorage(spu_id, SPU_MBox_Status) & 1));
    u32 spu_status = sysSpuRawReadProblemStorage(spu_id, SPU_Out_MBox); // reading flags
    sysSpuRawWriteProblemStorage(spu_id, SPU_In_MBox, 1);/// start computing batch

    // 8. Ждем ответа от SPU
    while (!(sysSpuRawReadProblemStorage(spu_id, SPU_MBox_Status) & 1));
    //u32 spu_status1 = sysSpuRawReadProblemStorage(spu_id, SPU_Out_MBox);
    //u32 spu_status2 = sysSpuRawReadProblemStorage(spu_id, SPU_Out_MBox);
    //Console_IntPrint("SPU Statu1: ", 12, spu_status1);
    //Console_IntPrint("SPU Statu2: ", 12, spu_status2);

    // ========================================================================
    // 9. КОНСОЛЬНЫЙ ВЫВОД РЕЗУЛЬТАТОВ ТЕСТА
    // ========================================================================
    /*Console_print("=== VERIFY LAYER 0 ===");
    Console_IntPrint("L0 dW[0] ", 9, (int)spu_0_out[0].dW[0]);
    Console_IntPrint("L0 dW[1] ", 9, (int)spu_0_out[0].dW[1]);
    Console_IntPrint("L0 dW[2] ", 9, (int)spu_0_out[0].dW[2]);
    Console_IntPrint("L0 dW[3] ", 9, (int)spu_0_out[0].dW[3]);
    Console_IntPrint("L0 dW[4] ", 9, (int)spu_0_out[0].dW[4]);
    Console_IntPrint("L0 dW[5] ", 9, (int)spu_0_out[0].dW[5]);
    Console_IntPrint("L0 db[0] ", 9, (int)spu_0_out[0].db[0]);
    Console_IntPrint("L0 db[1] ", 9, (int)spu_0_out[0].db[1]);*/

    Console_print("=== VERIFY LAYER 1 ===");
    Console_IntPrint("L0 dW[0] ", 9, (int)spu_0_out[1].dW[0]);
    Console_IntPrint("L0 dW[1] ", 9, (int)spu_0_out[1].dW[1]);
    Console_IntPrint("L0 db[0] ", 9, (int)spu_0_out[1].db[0]);

}



int main(){

    INIT(); 
	//runTestTransfer();
    runHardTest();
	while(1){
		PrepareScreen();
		Console_SHOW();
		if(EndScreen()){
			break;
		}
	}
	TTFUnloadFont();
	ya2d_deinit();
	sysProcessExit(0);
}