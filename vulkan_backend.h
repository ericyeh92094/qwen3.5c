/* Vulkan compute engine for the Qwen3.5 (version 2) forward pass used by runq.c.
 *
 * Everything between the embedding lookup and the logits runs on the GPU: a whole
 * batch of up to VKQ_TB tokens (prompt prefill) or a single token (decoding) is
 * recorded into ONE command buffer and submitted once. Weights are uploaded once into
 * storage buffers; the Q8_0 matvec kernel reads each weight word a single time and
 * accumulates the dot products of all tokens in the batch.
 *
 * The kernels live in shaders/*.comp and are embedded as SPIR-V in vulkan_shaders.h
 * (regenerate with `make shader`). Every function reports failure by return value so
 * runq.c can fall back to the CPU kernels.
 */
#ifndef RUNQ_VULKAN_BACKEND_H
#define RUNQ_VULKAN_BACKEND_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "vulkan_shaders.h"

#define VKQ_TB 8              // tokens per batch (matches the matvec kernel)
#define VKQ_NSPEC 56          // specialization constants shared by every kernel
#define VKQ_MAX_SETS 4096

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDescriptorSet set;
} VkqTensor;

/* Model description filled in by runq.c. Tensor arrays are indexed by full-attention
 * layer (wq..wo), linear-attention layer (lin_*) or layer (w1..w3). */
typedef struct {
    int dim, hidden, n_layers, n_heads, n_kv_heads, head_dim, rope_dim, seq_len;
    int group_size, vocab, n_full, n_linear;
    int key_heads, value_heads, key_dim, value_dim, conv_k, zero_centered;
    float att_scale;
    unsigned full_mask;
    const float *rms_att, *rms_ffn, *rms_final, *q_norm, *k_norm;
    const float *a_log, *dt_bias, *lin_norm, *rope_cos, *rope_sin;
    VkqTensor **wq, **wk, **wv, **wo;
    VkqTensor **lin_qkv, **lin_z, **lin_b, **lin_a, **lin_conv, **lin_out;
    VkqTensor **w1, **w2, **w3;
    VkqTensor **wcls;          // classifier split into row chunks
    int cls_chunks, cls_chunk_rows;
} VkqModelDesc;

enum { VKQ_K_MATVEC, VKQ_K_RMSNORM, VKQ_K_QUANTIZE, VKQ_K_SWIGLU, VKQ_K_QKPREP,
       VKQ_K_ATTENTION, VKQ_K_CONV, VKQ_K_L2NORM, VKQ_K_REC, VKQ_K_COUNT };

typedef struct {
    int ready, engine_ready;
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    VkPhysicalDeviceMemoryProperties memory_properties;
    char device_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    uint64_t max_buffer;       // largest single storage buffer
    uint32_t grid_w;
    int group_size;
    VkDescriptorSetLayout set0_layout, set1_layout;
    VkPipelineLayout pipeline_layout;
    VkShaderModule modules[VKQ_K_COUNT];
    VkPipeline pipelines[VKQ_K_COUNT];
    VkDescriptorPool descriptor_pool;
    VkDescriptorSet set0, dummy_set1;
    VkCommandPool command_pool;
    VkCommandBuffer command_buffer;
    VkFence fence;
    VkBuffer act, kcache, vcache, lin, scores, params;
    VkDeviceMemory act_mem, kcache_mem, vcache_mem, lin_mem, scores_mem, params_mem;
    float *act_mapped;
    VkBuffer staging;
    VkDeviceMemory staging_mem;
    uint8_t *staging_mapped;
    VkDeviceSize staging_size;
    VkqTensor **tensors;
    uint32_t n_tensors, tensor_capacity;
    // layout of the activation buffer (in words) and of the parameter buffer (in floats)
    uint32_t qw, qstride;
    uint32_t x_b, x_s, xb_b, xb_s, hb_b, hb_s, hb2_b, hb2_s, xq_b, xq_s, hq_b, hq_s;
    uint32_t qraw_b, qraw_s, qn_b, qn_s, kf_b, kf_s, v_b, v_s;
    uint32_t lqkv_b, lqkv_s, lz_b, lz_s, lb_b, lb_s, la_b, la_s, log_b;
    uint32_t p_att, p_ffn, p_final, p_qnorm, p_knorm, p_alog, p_dtb, p_lnorm, p_cos, p_sin;
    uint32_t lrec_b;
    VkqModelDesc desc;
    int cur_kernel;
    VkDescriptorSet cur_set1;
} VkqContext;

static VkqContext vkq;

#define VKQ_STAGING_BYTES (16u << 20)

#define VKQ_TRY(call) do { \
    VkResult vkq_result_ = (call); \
    if (vkq_result_ != VK_SUCCESS) { \
        fprintf(stderr, "Vulkan: %s failed (%d)\n", #call, (int)vkq_result_); \
        return -1; \
    } \
} while (0)

static int vkq_find_memory(uint32_t type_bits, VkMemoryPropertyFlags required) {
    for (uint32_t i = 0; i < vkq.memory_properties.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) &&
            (vkq.memory_properties.memoryTypes[i].propertyFlags & required) == required)
            return (int)i;
    }
    return -1;
}

static int vkq_create_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                             VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags required,
                             VkBuffer *buffer, VkDeviceMemory *memory, VkMemoryPropertyFlags *got) {
    VkBufferCreateInfo info = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(vkq.device, &info, NULL, buffer) != VK_SUCCESS)
        return -1;

    VkMemoryRequirements requirements;
    vkGetBufferMemoryRequirements(vkq.device, *buffer, &requirements);
    int type = vkq_find_memory(requirements.memoryTypeBits, preferred);
    VkMemoryPropertyFlags chosen = preferred;
    if (type < 0) {
        type = vkq_find_memory(requirements.memoryTypeBits, required);
        chosen = required;
    }
    if (type < 0) {
        vkDestroyBuffer(vkq.device, *buffer, NULL);
        *buffer = VK_NULL_HANDLE;
        return -1;
    }
    (void)chosen;

    VkMemoryAllocateInfo allocate = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = (uint32_t)type;
    if (vkAllocateMemory(vkq.device, &allocate, NULL, memory) != VK_SUCCESS) {
        vkDestroyBuffer(vkq.device, *buffer, NULL);
        *buffer = VK_NULL_HANDLE;
        *memory = VK_NULL_HANDLE;
        return -1;
    }
    if (vkBindBufferMemory(vkq.device, *buffer, *memory, 0) != VK_SUCCESS) {
        vkFreeMemory(vkq.device, *memory, NULL);
        vkDestroyBuffer(vkq.device, *buffer, NULL);
        *buffer = VK_NULL_HANDLE;
        *memory = VK_NULL_HANDLE;
        return -1;
    }
    if (got)
        *got = vkq.memory_properties.memoryTypes[type].propertyFlags;
    return 0;
}

static int vkq_submit_wait(void) {
    VkSubmitInfo submit = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &vkq.command_buffer;
    VKQ_TRY(vkResetFences(vkq.device, 1, &vkq.fence));
    VKQ_TRY(vkQueueSubmit(vkq.queue, 1, &submit, vkq.fence));
    VKQ_TRY(vkWaitForFences(vkq.device, 1, &vkq.fence, VK_TRUE, UINT64_MAX));
    return 0;
}

static int vkq_begin_commands(void) {
    VkCommandBufferBeginInfo begin = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKQ_TRY(vkResetCommandBuffer(vkq.command_buffer, 0));
    VKQ_TRY(vkBeginCommandBuffer(vkq.command_buffer, &begin));
    return 0;
}

static int vkq_ensure_staging(void) {
    if (vkq.staging_mapped)
        return 0;
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (vkq_create_buffer(VKQ_STAGING_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host, host,
                          &vkq.staging, &vkq.staging_mem, NULL) != 0)
        return -1;
    VKQ_TRY(vkMapMemory(vkq.device, vkq.staging_mem, 0, VK_WHOLE_SIZE, 0, (void **)&vkq.staging_mapped));
    vkq.staging_size = VKQ_STAGING_BYTES;
    return 0;
}

// Copies host data into a device buffer through the staging buffer.
static int vkq_staged_copy(VkBuffer dst, VkDeviceSize dst_offset, const void *src, VkDeviceSize bytes) {
    if (vkq_ensure_staging() != 0)
        return -1;
    for (VkDeviceSize done = 0; done < bytes;) {
        VkDeviceSize chunk = bytes - done;
        if (chunk > vkq.staging_size)
            chunk = vkq.staging_size;
        memcpy(vkq.staging_mapped, (const uint8_t *)src + done, (size_t)chunk);
        if (vkq_begin_commands() != 0)
            return -1;
        VkBufferCopy region = { 0, dst_offset + done, chunk };
        vkCmdCopyBuffer(vkq.command_buffer, vkq.staging, dst, 1, &region);
        if (vkEndCommandBuffer(vkq.command_buffer) != VK_SUCCESS || vkq_submit_wait() != 0)
            return -1;
        done += chunk;
    }
    return 0;
}

static const VkMemoryPropertyFlags VKQ_HOST =
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
static const VkMemoryPropertyFlags VKQ_FAST_HOST =
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

/* Creates a device storage buffer and fills the leading parts from host memory. */
static int vkq_create_filled(VkDeviceSize size, VkBufferUsageFlags extra,
                             const void *const *srcs, const VkDeviceSize *src_bytes, int n_srcs,
                             VkBuffer *buffer, VkDeviceMemory *memory) {
    VkMemoryPropertyFlags got = 0;
    if (size > vkq.max_buffer ||
        vkq_create_buffer(size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | extra,
                          VKQ_FAST_HOST, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, buffer, memory, &got) != 0)
        return -1;
    int result = 0;
    VkDeviceSize offset = 0;
    uint8_t *mapped = NULL;
    if ((got & VKQ_FAST_HOST) == VKQ_FAST_HOST &&
        vkMapMemory(vkq.device, *memory, 0, VK_WHOLE_SIZE, 0, (void **)&mapped) != VK_SUCCESS)
        mapped = NULL;
    for (int i = 0; i < n_srcs && result == 0; i++) {
        if (mapped)
            memcpy(mapped + offset, srcs[i], (size_t)src_bytes[i]);
        else
            result = vkq_staged_copy(*buffer, offset, srcs[i], src_bytes[i]);
        offset += src_bytes[i];
    }
    if (mapped)
        vkUnmapMemory(vkq.device, *memory);
    if (result != 0) {
        vkDestroyBuffer(vkq.device, *buffer, NULL);
        vkFreeMemory(vkq.device, *memory, NULL);
        *buffer = VK_NULL_HANDLE;
        *memory = VK_NULL_HANDLE;
    }
    return result;
}

static void vkq_write_set_buffer(VkDescriptorSet set, uint32_t binding, VkBuffer buffer) {
    VkDescriptorBufferInfo info = { buffer, 0, VK_WHOLE_SIZE };
    VkWriteDescriptorSet write = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = set;
    write.dstBinding = binding;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &info;
    vkUpdateDescriptorSets(vkq.device, 1, &write, 0, NULL);
}

static void vkq_free_tensor(VkqTensor *t) {
    if (!t)
        return;
    if (vkq.device) {
        vkDestroyBuffer(vkq.device, t->buffer, NULL);
        vkFreeMemory(vkq.device, t->memory, NULL);
    }
    free(t);
}

static int vkq_pick_device(VkPhysicalDevice *devices, uint32_t count, int forced) {
    for (uint32_t i = 0; i < count; i++) {
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(devices[i], &properties);
        if (forced >= 0 ? (int)i == forced : properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU)
            return (int)i;
    }
    return -1;
}

static const uint32_t *const vkq_spv_code[VKQ_K_COUNT] = {
    spv_matvec, spv_rmsnorm, spv_quantize, spv_swiglu, spv_qk_prep,
    spv_attention, spv_conv_silu, spv_l2norm, spv_linear_rec,
};
static const size_t vkq_spv_size[VKQ_K_COUNT] = {
    sizeof(spv_matvec), sizeof(spv_rmsnorm), sizeof(spv_quantize), sizeof(spv_swiglu),
    sizeof(spv_qk_prep), sizeof(spv_attention), sizeof(spv_conv_silu), sizeof(spv_l2norm),
    sizeof(spv_linear_rec),
};

/* Creates the device, descriptor layouts and command objects. VKQ_DEVICE=<index> selects a
 * specific device (including software ones such as llvmpipe); by default the first
 * non-CPU device is used. */
static int vkq_init(int group_size) {
    memset(&vkq, 0, sizeof(vkq));
    if (group_size <= 0 || group_size % 4 != 0 || group_size > 256) {
        fprintf(stderr, "Vulkan: unsupported quantization group size %d\n", group_size);
        return -1;
    }
    vkq.group_size = group_size;

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "runq";
    app.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo instance_info = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    instance_info.pApplicationInfo = &app;
    VKQ_TRY(vkCreateInstance(&instance_info, NULL, &vkq.instance));

    uint32_t device_count = 0;
    VKQ_TRY(vkEnumeratePhysicalDevices(vkq.instance, &device_count, NULL));
    if (device_count == 0) {
        fprintf(stderr, "Vulkan: no devices found\n");
        return -1;
    }
    if (device_count > 16)
        device_count = 16;
    VkPhysicalDevice devices[16];
    VKQ_TRY(vkEnumeratePhysicalDevices(vkq.instance, &device_count, devices));

    const char *forced_env = getenv("VKQ_DEVICE");
    int index = vkq_pick_device(devices, device_count, forced_env ? atoi(forced_env) : -1);
    if (index < 0) {
        fprintf(stderr, "Vulkan: no suitable GPU found (set VKQ_DEVICE=<index> to force a device)\n");
        return -1;
    }
    vkq.physical = devices[index];

    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(vkq.physical, &properties);
    vkGetPhysicalDeviceMemoryProperties(vkq.physical, &vkq.memory_properties);
    snprintf(vkq.device_name, sizeof(vkq.device_name), "%s", properties.deviceName);
    const VkPhysicalDeviceLimits *limits = &properties.limits;
    if (limits->maxPushConstantsSize < 64 ||
        limits->maxComputeWorkGroupSize[0] < 256 ||
        limits->maxComputeWorkGroupInvocations < 256 ||
        limits->maxComputeSharedMemorySize < 8192 ||
        limits->maxBoundDescriptorSets < 2 ||
        limits->maxPerStageDescriptorStorageBuffers < 8 ||
        limits->maxComputeWorkGroupCount[0] < 65535 ||
        limits->maxComputeWorkGroupCount[1] < 4096 ||
        limits->maxComputeWorkGroupCount[2] < VKQ_TB) {
        fprintf(stderr, "Vulkan: device %s lacks required compute limits\n", vkq.device_name);
        return -1;
    }
    vkq.grid_w = 65535u;
    vkq.max_buffer = limits->maxStorageBufferRange;
    if (vkq.max_buffer > 0x7fffffffu)
        vkq.max_buffer = 0x7fffffffu;

    uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(vkq.physical, &family_count, NULL);
    VkQueueFamilyProperties families[16];
    if (family_count > 16)
        family_count = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(vkq.physical, &family_count, families);
    int family = -1;
    for (uint32_t i = 0; i < family_count; i++)
        if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { family = (int)i; break; }
    if (family < 0) {
        fprintf(stderr, "Vulkan: no compute queue\n");
        return -1;
    }
    vkq.queue_family = (uint32_t)family;

    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    queue_info.queueFamilyIndex = vkq.queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    VKQ_TRY(vkCreateDevice(vkq.physical, &device_info, NULL, &vkq.device));
    vkGetDeviceQueue(vkq.device, vkq.queue_family, 0, &vkq.queue);

    VkDescriptorSetLayoutBinding bindings[7];
    memset(bindings, 0, sizeof(bindings));
    for (uint32_t i = 0; i < 7; i++) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo layout_info = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    layout_info.bindingCount = 7;
    layout_info.pBindings = bindings;
    VKQ_TRY(vkCreateDescriptorSetLayout(vkq.device, &layout_info, NULL, &vkq.set0_layout));
    layout_info.bindingCount = 1;
    VKQ_TRY(vkCreateDescriptorSetLayout(vkq.device, &layout_info, NULL, &vkq.set1_layout));

    VkDescriptorSetLayout set_layouts[2] = { vkq.set0_layout, vkq.set1_layout };
    VkPushConstantRange push_range = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 64 };
    VkPipelineLayoutCreateInfo pipeline_layout_info = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pipeline_layout_info.setLayoutCount = 2;
    pipeline_layout_info.pSetLayouts = set_layouts;
    pipeline_layout_info.pushConstantRangeCount = 1;
    pipeline_layout_info.pPushConstantRanges = &push_range;
    VKQ_TRY(vkCreatePipelineLayout(vkq.device, &pipeline_layout_info, NULL, &vkq.pipeline_layout));

    for (int k = 0; k < VKQ_K_COUNT; k++) {
        VkShaderModuleCreateInfo shader_info = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        shader_info.codeSize = vkq_spv_size[k];
        shader_info.pCode = vkq_spv_code[k];
        VKQ_TRY(vkCreateShaderModule(vkq.device, &shader_info, NULL, &vkq.modules[k]));
    }

    VkDescriptorPoolSize pool_size = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VKQ_MAX_SETS + 16 };
    VkDescriptorPoolCreateInfo pool_info = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    pool_info.maxSets = VKQ_MAX_SETS;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    VKQ_TRY(vkCreateDescriptorPool(vkq.device, &pool_info, NULL, &vkq.descriptor_pool));

    VkCommandPoolCreateInfo command_pool_info = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    command_pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    command_pool_info.queueFamilyIndex = vkq.queue_family;
    VKQ_TRY(vkCreateCommandPool(vkq.device, &command_pool_info, NULL, &vkq.command_pool));
    VkCommandBufferAllocateInfo command_info = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    command_info.commandPool = vkq.command_pool;
    command_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_info.commandBufferCount = 1;
    VKQ_TRY(vkAllocateCommandBuffers(vkq.device, &command_info, &vkq.command_buffer));
    VkFenceCreateInfo fence_info = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VKQ_TRY(vkCreateFence(vkq.device, &fence_info, NULL, &vkq.fence));

    vkq.ready = 1;
    return 0;
}

/* Uploads one quantized tensor (n_elems int8 values followed by n_elems/group_size scales).
 * Returns NULL if the tensor can't be placed on the GPU. */
static VkqTensor *vkq_upload(const int8_t *q, const float *s, uint64_t n_elems) {
    if (!vkq.ready || n_elems % (uint64_t)vkq.group_size != 0 || n_elems % 16 != 0)
        return NULL;
    VkDeviceSize scale_bytes = (VkDeviceSize)(n_elems / (uint64_t)vkq.group_size) * sizeof(float);
    VkqTensor *t = calloc(1, sizeof(*t));
    if (!t)
        return NULL;
    const void *srcs[2] = { q, s };
    VkDeviceSize sizes[2] = { n_elems, scale_bytes };
    if (vkq_create_filled(n_elems + scale_bytes, 0, srcs, sizes, 2, &t->buffer, &t->memory) != 0) {
        free(t);
        return NULL;
    }
    VkDescriptorSetAllocateInfo allocate = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocate.descriptorPool = vkq.descriptor_pool;
    allocate.descriptorSetCount = 1;
    allocate.pSetLayouts = &vkq.set1_layout;
    if (vkAllocateDescriptorSets(vkq.device, &allocate, &t->set) != VK_SUCCESS) {
        vkq_free_tensor(t);
        return NULL;
    }
    vkq_write_set_buffer(t->set, 0, t->buffer);
    if (vkq.n_tensors == vkq.tensor_capacity) {
        uint32_t capacity = vkq.tensor_capacity ? vkq.tensor_capacity * 2 : 256;
        VkqTensor **grown = realloc(vkq.tensors, capacity * sizeof(*grown));
        if (!grown) {
            vkq_free_tensor(t);
            return NULL;
        }
        vkq.tensors = grown;
        vkq.tensor_capacity = capacity;
    }
    vkq.tensors[vkq.n_tensors++] = t;
    return t;
}

static uint32_t vkq_align(uint32_t v) { return (v + 63u) & ~63u; }

static uint32_t vkq_float_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

/* Allocates the activation, cache and parameter buffers and builds the specialized
 * pipelines for this model. */
static int vkq_engine_setup(const VkqModelDesc *desc) {
    const VkqModelDesc *m = desc;
    vkq.desc = *desc;
    int gs = m->group_size;
    int all_heads = m->n_heads * m->head_dim;
    int kv_dim = m->n_kv_heads * m->head_dim;
    int conv_dim = 2 * m->key_dim * m->key_heads + m->value_dim * m->value_heads;
    int value_total = m->value_heads * m->value_dim;
    (void)value_total;

    if (m->head_dim > 512 || m->key_dim > 256 || m->value_dim > 256 ||
        m->conv_k < 2 || m->conv_k - 1 > 8 || gs != vkq.group_size ||
        m->rope_dim > m->head_dim || m->n_heads % m->n_kv_heads != 0 ||
        m->value_heads % m->key_heads != 0 || m->dim % gs != 0 || m->hidden % gs != 0 ||
        all_heads % gs != 0 || (m->value_heads * m->value_dim) % gs != 0) {
        fprintf(stderr, "Vulkan: model dimensions not supported by the GPU kernels\n");
        return -1;
    }
    int value_dim_total = m->value_heads * m->value_dim;
    int qmax = m->dim;
    if (m->hidden > qmax) qmax = m->hidden;
    if (all_heads > qmax) qmax = all_heads;
    if (value_dim_total > qmax) qmax = value_dim_total;
    qmax = (qmax + gs - 1) / gs * gs;
    vkq.qw = (uint32_t)qmax / 4u;
    vkq.qstride = vkq.qw + (uint32_t)(qmax / gs);

    uint32_t xb_width = (uint32_t)(m->dim > all_heads ? m->dim : all_heads);
    uint32_t cursor = 0;
    #define VKQ_REGION(base, stride, width) do { \
        vkq.base = cursor; vkq.stride = vkq_align(width); cursor += VKQ_TB * vkq.stride; } while (0)
    VKQ_REGION(x_b, x_s, (uint32_t)m->dim);
    VKQ_REGION(xb_b, xb_s, xb_width);
    VKQ_REGION(hb_b, hb_s, (uint32_t)m->hidden);
    VKQ_REGION(hb2_b, hb2_s, (uint32_t)m->hidden);
    VKQ_REGION(xq_b, xq_s, vkq.qstride);
    VKQ_REGION(hq_b, hq_s, vkq.qstride);
    VKQ_REGION(qraw_b, qraw_s, (uint32_t)all_heads * 2u);
    VKQ_REGION(qn_b, qn_s, (uint32_t)all_heads);
    VKQ_REGION(kf_b, kf_s, (uint32_t)kv_dim);
    VKQ_REGION(v_b, v_s, (uint32_t)kv_dim);
    VKQ_REGION(lqkv_b, lqkv_s, (uint32_t)conv_dim);
    VKQ_REGION(lz_b, lz_s, (uint32_t)value_dim_total);
    VKQ_REGION(lb_b, lb_s, (uint32_t)m->value_heads);
    VKQ_REGION(la_b, la_s, (uint32_t)m->value_heads);
    #undef VKQ_REGION
    vkq.log_b = cursor;
    cursor += vkq_align((uint32_t)m->vocab);
    uint64_t act_bytes = (uint64_t)cursor * 4u;

    // parameter buffer
    uint64_t half = (uint64_t)m->rope_dim / 2u;
    uint64_t cursor_p = 0;
    #define VKQ_PARAM(field, count) do { vkq.field = (uint32_t)cursor_p; cursor_p += (count); } while (0)
    VKQ_PARAM(p_att, (uint64_t)m->n_layers * m->dim);
    VKQ_PARAM(p_ffn, (uint64_t)m->n_layers * m->dim);
    VKQ_PARAM(p_final, (uint64_t)m->dim);
    VKQ_PARAM(p_qnorm, (uint64_t)m->n_full * m->head_dim);
    VKQ_PARAM(p_knorm, (uint64_t)m->n_full * m->head_dim);
    VKQ_PARAM(p_alog, (uint64_t)m->n_linear * m->value_heads);
    VKQ_PARAM(p_dtb, (uint64_t)m->n_linear * m->value_heads);
    VKQ_PARAM(p_lnorm, (uint64_t)m->n_linear * m->value_dim);
    VKQ_PARAM(p_cos, (uint64_t)m->seq_len * half);
    VKQ_PARAM(p_sin, (uint64_t)m->seq_len * half);
    #undef VKQ_PARAM
    uint64_t param_bytes = cursor_p * 4u;
    if (cursor_p >= (1ull << 31) || param_bytes > vkq.max_buffer) {
        fprintf(stderr, "Vulkan: parameter buffer too large for this device (try a smaller -c)\n");
        return -1;
    }

    uint64_t kv_bytes = (uint64_t)(m->n_full ? m->n_full : 1) * m->seq_len * kv_dim * 4u;
    uint64_t conv_state = (uint64_t)m->n_linear * conv_dim * (m->conv_k - 1);
    uint64_t rec_state = (uint64_t)m->n_linear * m->value_heads * m->key_dim * m->value_dim;
    vkq.lrec_b = (uint32_t)conv_state;
    uint64_t lin_bytes = (conv_state + rec_state + 1) * 4u;
    uint64_t score_bytes = (uint64_t)VKQ_TB * m->n_heads * m->seq_len * 4u;
    if (act_bytes > vkq.max_buffer || kv_bytes > vkq.max_buffer ||
        lin_bytes > vkq.max_buffer || score_bytes > vkq.max_buffer ||
        conv_state + rec_state >= (1ull << 31) || kv_bytes / 4u >= (1ull << 32)) {
        fprintf(stderr, "Vulkan: context too large for this device's buffer limit "
                        "(%.0f MiB KV cache); use -c to shorten it\n", kv_bytes / 1048576.0);
        return -1;
    }

    float *host_params = calloc((size_t)cursor_p, sizeof(float));
    if (!host_params) {
        fprintf(stderr, "Vulkan: out of memory preparing parameters\n");
        return -1;
    }
    #define VKQ_COPY(field, src, count) do { if ((count) > 0) \
        memcpy(host_params + vkq.field, (src), (size_t)(count) * sizeof(float)); } while (0)
    VKQ_COPY(p_att, m->rms_att, (size_t)m->n_layers * m->dim);
    VKQ_COPY(p_ffn, m->rms_ffn, (size_t)m->n_layers * m->dim);
    VKQ_COPY(p_final, m->rms_final, (size_t)m->dim);
    VKQ_COPY(p_qnorm, m->q_norm, (size_t)m->n_full * m->head_dim);
    VKQ_COPY(p_knorm, m->k_norm, (size_t)m->n_full * m->head_dim);
    VKQ_COPY(p_alog, m->a_log, (size_t)m->n_linear * m->value_heads);
    VKQ_COPY(p_dtb, m->dt_bias, (size_t)m->n_linear * m->value_heads);
    VKQ_COPY(p_lnorm, m->lin_norm, (size_t)m->n_linear * m->value_dim);
    VKQ_COPY(p_cos, m->rope_cos, (size_t)m->seq_len * half);
    VKQ_COPY(p_sin, m->rope_sin, (size_t)m->seq_len * half);
    #undef VKQ_COPY
    const void *param_src[1] = { host_params };
    VkDeviceSize param_size[1] = { param_bytes };
    int result = vkq_create_filled(param_bytes, 0, param_src, param_size, 1, &vkq.params, &vkq.params_mem);
    free(host_params);
    if (result != 0) {
        fprintf(stderr, "Vulkan: couldn't allocate the parameter buffer\n");
        return -1;
    }

    const VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (vkq_create_buffer(act_bytes, storage, VKQ_HOST, VKQ_HOST, &vkq.act, &vkq.act_mem, NULL) != 0 ||
        vkq_create_buffer(kv_bytes, storage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &vkq.kcache, &vkq.kcache_mem, NULL) != 0 ||
        vkq_create_buffer(kv_bytes, storage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &vkq.vcache, &vkq.vcache_mem, NULL) != 0 ||
        vkq_create_buffer(lin_bytes, storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                          &vkq.lin, &vkq.lin_mem, NULL) != 0 ||
        vkq_create_buffer(score_bytes, storage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &vkq.scores, &vkq.scores_mem, NULL) != 0) {
        fprintf(stderr, "Vulkan: couldn't allocate the GPU activation/cache buffers "
                        "(%.0f MiB KV cache); use -c to shorten the context\n", kv_bytes * 2 / 1048576.0);
        return -1;
    }
    VKQ_TRY(vkMapMemory(vkq.device, vkq.act_mem, 0, VK_WHOLE_SIZE, 0, (void **)&vkq.act_mapped));

    VkDescriptorSetAllocateInfo allocate = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocate.descriptorPool = vkq.descriptor_pool;
    allocate.descriptorSetCount = 1;
    allocate.pSetLayouts = &vkq.set0_layout;
    VKQ_TRY(vkAllocateDescriptorSets(vkq.device, &allocate, &vkq.set0));
    allocate.pSetLayouts = &vkq.set1_layout;
    VKQ_TRY(vkAllocateDescriptorSets(vkq.device, &allocate, &vkq.dummy_set1));
    VkBuffer set0_buffers[7] = { vkq.act, vkq.act, vkq.kcache, vkq.vcache, vkq.lin, vkq.scores, vkq.params };
    for (uint32_t i = 0; i < 7; i++)
        vkq_write_set_buffer(vkq.set0, i, set0_buffers[i]);
    vkq_write_set_buffer(vkq.dummy_set1, 0, vkq.params);

    uint32_t spec[VKQ_NSPEC];
    memset(spec, 0, sizeof(spec));
    uint32_t base[] = {
        (uint32_t)m->dim, (uint32_t)m->hidden, (uint32_t)m->n_heads, (uint32_t)m->n_kv_heads,
        (uint32_t)m->head_dim, (uint32_t)m->rope_dim, (uint32_t)m->seq_len, (uint32_t)gs,
        (uint32_t)m->key_heads, (uint32_t)m->value_heads, (uint32_t)m->key_dim, (uint32_t)m->value_dim,
        (uint32_t)m->conv_k, (uint32_t)m->zero_centered, vkq_float_bits(m->att_scale), vkq.qw,
        vkq.x_b, vkq.x_s, vkq.xb_b, vkq.xb_s, vkq.hb_b, vkq.hb_s, vkq.hb2_b, vkq.hb2_s,
        vkq.xq_b, vkq.xq_s, vkq.hq_b, vkq.hq_s, vkq.qraw_b, vkq.qraw_s, vkq.qn_b, vkq.qn_s,
        vkq.kf_b, vkq.kf_s, vkq.v_b, vkq.v_s, vkq.lqkv_b, vkq.lqkv_s, vkq.lz_b, vkq.lz_s,
        vkq.lb_b, vkq.lb_s, vkq.la_b, vkq.la_s, vkq.log_b,
        vkq.p_att, vkq.p_ffn, vkq.p_final, vkq.p_qnorm, vkq.p_knorm, vkq.p_alog, vkq.p_dtb,
        vkq.p_lnorm, vkq.p_cos, vkq.p_sin, vkq.lrec_b,
    };
    if (sizeof(base) / sizeof(base[0]) != VKQ_NSPEC) {
        fprintf(stderr, "Vulkan: specialization table mismatch\n");
        return -1;
    }
    memcpy(spec, base, sizeof(base));
    VkSpecializationMapEntry entries[VKQ_NSPEC];
    for (uint32_t i = 0; i < VKQ_NSPEC; i++) {
        entries[i].constantID = i;
        entries[i].offset = i * 4u;
        entries[i].size = 4u;
    }
    VkSpecializationInfo spec_info = { VKQ_NSPEC, entries, sizeof(spec), spec };
    for (int k = 0; k < VKQ_K_COUNT; k++) {
        VkComputePipelineCreateInfo info = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = vkq.modules[k];
        info.stage.pName = "main";
        info.stage.pSpecializationInfo = &spec_info;
        info.layout = vkq.pipeline_layout;
        VKQ_TRY(vkCreateComputePipelines(vkq.device, VK_NULL_HANDLE, 1, &info, NULL, &vkq.pipelines[k]));
    }
    vkq.engine_ready = 1;
    return 0;
}

static void vkq_barrier(void) {
    VkMemoryBarrier barrier = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(vkq.command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, NULL, 0, NULL);
}

static void vkq_dispatch(int kernel, VkDescriptorSet set1, const uint32_t *push, uint32_t count,
                         uint32_t gx, uint32_t gy, uint32_t gz) {
    uint32_t words[16] = { 0 };
    for (uint32_t i = 0; i < count && i < 16; i++)
        words[i] = push[i];
    if (!set1)
        set1 = vkq.dummy_set1;
    if (vkq.cur_kernel != kernel) {
        vkCmdBindPipeline(vkq.command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, vkq.pipelines[kernel]);
        vkq.cur_kernel = kernel;
    }
    if (vkq.cur_set1 != set1) {
        vkCmdBindDescriptorSets(vkq.command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                vkq.pipeline_layout, 1, 1, &set1, 0, NULL);
        vkq.cur_set1 = set1;
    }
    vkCmdPushConstants(vkq.command_buffer, vkq.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 64, words);
    vkCmdDispatch(vkq.command_buffer, gx, gy, gz);
}

static void vkq_matvec(const VkqTensor *w, uint32_t n, uint32_t d, uint32_t x_off, uint32_t x_stride,
                       uint32_t out_off, uint32_t out_stride, uint32_t tokens, uint32_t add) {
    uint32_t gw = vkq.grid_w;
    uint32_t push[10] = { n, d, (uint32_t)(((uint64_t)n * d) / 4u), x_off, x_stride,
                          out_off, out_stride, gw, tokens, add };
    uint32_t groups = (d + 3u) / 4u;
    uint32_t gx = groups < gw ? groups : gw;
    push[7] = gx;
    vkq_dispatch(VKQ_K_MATVEC, w->set, push, 10, gx, (groups + gx - 1u) / gx, 1);
}

static void vkq_rmsnorm(uint32_t in_b, uint32_t in_s, uint32_t out_b, uint32_t out_s,
                        uint32_t n, uint32_t weight_off, uint32_t zero_centered, uint32_t tokens) {
    uint32_t push[7] = { in_b, in_s, out_b, out_s, n, weight_off, zero_centered };
    vkq_dispatch(VKQ_K_RMSNORM, NULL, push, 7, 1, 1, tokens);
}

static void vkq_quantize(uint32_t in_b, uint32_t in_s, uint32_t out_b, uint32_t out_s,
                         uint32_t n, uint32_t tokens) {
    uint32_t push[4] = { in_b, in_s, out_b, out_s };
    vkq_dispatch(VKQ_K_QUANTIZE, NULL, push, 4, n / (uint32_t)vkq.group_size, 1, tokens);
}

/* Runs the transformer on `tokens` (<= VKQ_TB) consecutive positions starting at pos0.
 * `embeddings` holds tokens * dim floats. When want_logits is set the logits of the last
 * token are copied to logits_out. One command buffer, one submit. */
static int vkq_forward(const float *embeddings, int tokens, int pos0, int want_logits, float *logits_out) {
    const VkqModelDesc *m = &vkq.desc;
    if (!vkq.engine_ready || tokens < 1 || tokens > VKQ_TB || pos0 < 0 || pos0 + tokens > m->seq_len)
        return -1;
    uint32_t T = (uint32_t)tokens, dim = (uint32_t)m->dim, hidden = (uint32_t)m->hidden;
    uint32_t all_heads = (uint32_t)(m->n_heads * m->head_dim);
    uint32_t kv_dim = (uint32_t)(m->n_kv_heads * m->head_dim);
    uint32_t value_total = (uint32_t)(m->value_heads * m->value_dim);
    uint32_t key_total = (uint32_t)(m->key_heads * m->key_dim);
    uint32_t conv_dim = 2u * key_total + value_total;
    uint32_t zc_attn = 1u, zc = (uint32_t)m->zero_centered;

    for (uint32_t t = 0; t < T; t++)
        memcpy(vkq.act_mapped + vkq.x_b + t * vkq.x_s, embeddings + (size_t)t * dim, dim * sizeof(float));

    if (vkq_begin_commands() != 0)
        return -1;
    VkDescriptorSet set0 = vkq.set0;
    vkCmdBindDescriptorSets(vkq.command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                            vkq.pipeline_layout, 0, 1, &set0, 0, NULL);
    vkq.cur_kernel = -1;
    vkq.cur_set1 = VK_NULL_HANDLE;

    if (pos0 == 0 && m->n_linear > 0) {
        vkCmdFillBuffer(vkq.command_buffer, vkq.lin, 0, VK_WHOLE_SIZE, 0);
        VkMemoryBarrier fill = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        fill.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        fill.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(vkq.command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &fill, 0, NULL, 0, NULL);
    }

    int full_layer = 0, linear_layer = 0;
    for (int l = 0; l < m->n_layers; l++) {
        vkq_rmsnorm(vkq.x_b, vkq.x_s, vkq.xb_b, vkq.xb_s, dim, vkq.p_att + (uint32_t)l * dim, zc_attn, T);
        vkq_barrier();
        vkq_quantize(vkq.xb_b, vkq.xb_s, vkq.xq_b, vkq.xq_s, dim, T);
        vkq_barrier();

        if (!(m->full_mask & (1u << l))) {
            int li = linear_layer++;
            vkq_matvec(m->lin_qkv[li], dim, conv_dim, vkq.xq_b, vkq.xq_s, vkq.lqkv_b, vkq.lqkv_s, T, 0);
            vkq_matvec(m->lin_z[li], dim, value_total, vkq.xq_b, vkq.xq_s, vkq.lz_b, vkq.lz_s, T, 0);
            vkq_matvec(m->lin_b[li], dim, (uint32_t)m->value_heads, vkq.xq_b, vkq.xq_s, vkq.lb_b, vkq.lb_s, T, 0);
            vkq_matvec(m->lin_a[li], dim, (uint32_t)m->value_heads, vkq.xq_b, vkq.xq_s, vkq.la_b, vkq.la_s, T, 0);
            vkq_barrier();
            uint32_t conv_push[3] = { (uint32_t)li, T, (uint32_t)pos0 };
            vkq_dispatch(VKQ_K_CONV, m->lin_conv[li]->set, conv_push, 3, (conv_dim + 63u) / 64u, 1, 1);
            vkq_barrier();
            vkq_dispatch(VKQ_K_L2NORM, NULL, NULL, 0, 2u * (uint32_t)m->key_heads, 1, T);
            vkq_barrier();
            vkq_dispatch(VKQ_K_REC, NULL, conv_push, 2, (uint32_t)m->value_heads, 1, 1);
            vkq_barrier();
            vkq_quantize(vkq.lqkv_b + 2u * key_total, vkq.lqkv_s, vkq.xq_b, vkq.xq_s, value_total, T);
            vkq_barrier();
            vkq_matvec(m->lin_out[li], value_total, dim, vkq.xq_b, vkq.xq_s, vkq.x_b, vkq.x_s, T, 1);
        } else {
            int fl = full_layer++;
            vkq_matvec(m->wq[fl], dim, 2u * all_heads, vkq.xq_b, vkq.xq_s, vkq.qraw_b, vkq.qraw_s, T, 0);
            vkq_matvec(m->wk[fl], dim, kv_dim, vkq.xq_b, vkq.xq_s, vkq.kf_b, vkq.kf_s, T, 0);
            vkq_matvec(m->wv[fl], dim, kv_dim, vkq.xq_b, vkq.xq_s, vkq.v_b, vkq.v_s, T, 0);
            vkq_barrier();
            uint32_t cache_off = (uint32_t)((uint64_t)fl * m->seq_len * kv_dim);
            uint32_t prep_push[3] = { (uint32_t)pos0, cache_off, (uint32_t)fl };
            vkq_dispatch(VKQ_K_QKPREP, NULL, prep_push, 3, (uint32_t)(m->n_heads + m->n_kv_heads), 1, T);
            vkq_barrier();
            vkq_dispatch(VKQ_K_ATTENTION, NULL, prep_push, 2, (uint32_t)m->n_heads, 1, T);
            vkq_barrier();
            vkq_quantize(vkq.xb_b, vkq.xb_s, vkq.xq_b, vkq.xq_s, all_heads, T);
            vkq_barrier();
            vkq_matvec(m->wo[fl], all_heads, dim, vkq.xq_b, vkq.xq_s, vkq.x_b, vkq.x_s, T, 1);
        }
        vkq_barrier();

        vkq_rmsnorm(vkq.x_b, vkq.x_s, vkq.xb_b, vkq.xb_s, dim, vkq.p_ffn + (uint32_t)l * dim, zc, T);
        vkq_barrier();
        vkq_quantize(vkq.xb_b, vkq.xb_s, vkq.xq_b, vkq.xq_s, dim, T);
        vkq_barrier();
        vkq_matvec(m->w1[l], dim, hidden, vkq.xq_b, vkq.xq_s, vkq.hb_b, vkq.hb_s, T, 0);
        vkq_matvec(m->w3[l], dim, hidden, vkq.xq_b, vkq.xq_s, vkq.hb2_b, vkq.hb2_s, T, 0);
        vkq_barrier();
        vkq_dispatch(VKQ_K_SWIGLU, NULL, NULL, 0, (hidden + 63u) / 64u, 1, T);
        vkq_barrier();
        vkq_quantize(vkq.hb_b, vkq.hb_s, vkq.hq_b, vkq.hq_s, hidden, T);
        vkq_barrier();
        vkq_matvec(m->w2[l], hidden, dim, vkq.hq_b, vkq.hq_s, vkq.x_b, vkq.x_s, T, 1);
        vkq_barrier();
    }

    if (want_logits) {
        vkq_rmsnorm(vkq.x_b + (T - 1u) * vkq.x_s, 0, vkq.xb_b, 0, dim, vkq.p_final, zc, 1);
        vkq_barrier();
        vkq_quantize(vkq.xb_b, 0, vkq.xq_b, 0, dim, 1);
        vkq_barrier();
        for (int c = 0; c < m->cls_chunks; c++) {
            uint32_t row0 = (uint32_t)c * (uint32_t)m->cls_chunk_rows;
            uint32_t rows = (uint32_t)m->vocab - row0;
            if (rows > (uint32_t)m->cls_chunk_rows)
                rows = (uint32_t)m->cls_chunk_rows;
            vkq_matvec(m->wcls[c], dim, rows, vkq.xq_b, 0, vkq.log_b + row0, 0, 1, 0);
        }
    }
    if (vkEndCommandBuffer(vkq.command_buffer) != VK_SUCCESS || vkq_submit_wait() != 0)
        return -1;
    if (want_logits)
        memcpy(logits_out, vkq.act_mapped + vkq.log_b, (size_t)m->vocab * sizeof(float));
    return 0;
}

static void vkq_shutdown(void) {
    if (vkq.device) {
        vkDeviceWaitIdle(vkq.device);
        for (uint32_t i = 0; i < vkq.n_tensors; i++)
            vkq_free_tensor(vkq.tensors[i]);
        free(vkq.tensors);
        VkBuffer buffers[] = { vkq.act, vkq.kcache, vkq.vcache, vkq.lin, vkq.scores, vkq.params, vkq.staging };
        VkDeviceMemory memories[] = { vkq.act_mem, vkq.kcache_mem, vkq.vcache_mem, vkq.lin_mem,
                                      vkq.scores_mem, vkq.params_mem, vkq.staging_mem };
        for (int i = 0; i < 7; i++) {
            if (buffers[i]) vkDestroyBuffer(vkq.device, buffers[i], NULL);
            if (memories[i]) vkFreeMemory(vkq.device, memories[i], NULL);
        }
        for (int k = 0; k < VKQ_K_COUNT; k++) {
            if (vkq.pipelines[k]) vkDestroyPipeline(vkq.device, vkq.pipelines[k], NULL);
            if (vkq.modules[k]) vkDestroyShaderModule(vkq.device, vkq.modules[k], NULL);
        }
        if (vkq.fence) vkDestroyFence(vkq.device, vkq.fence, NULL);
        if (vkq.command_pool) vkDestroyCommandPool(vkq.device, vkq.command_pool, NULL);
        if (vkq.descriptor_pool) vkDestroyDescriptorPool(vkq.device, vkq.descriptor_pool, NULL);
        if (vkq.pipeline_layout) vkDestroyPipelineLayout(vkq.device, vkq.pipeline_layout, NULL);
        if (vkq.set0_layout) vkDestroyDescriptorSetLayout(vkq.device, vkq.set0_layout, NULL);
        if (vkq.set1_layout) vkDestroyDescriptorSetLayout(vkq.device, vkq.set1_layout, NULL);
        vkDestroyDevice(vkq.device, NULL);
    }
    if (vkq.instance)
        vkDestroyInstance(vkq.instance, NULL);
    memset(&vkq, 0, sizeof(vkq));
}

#endif
