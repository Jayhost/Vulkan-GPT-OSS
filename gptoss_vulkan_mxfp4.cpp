#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <string.h>
#include <fcntl.h>
#include <climits>
#include <cctype>
#include <stdbool.h>
#include <string>
#include <vector>
#include <unordered_map>
#include <chrono>
#include <queue>
#include <functional>
#include <algorithm>
#include <array>
#include <initializer_list>
#include <new>
#include <stdexcept>
#include <iostream>
#include <fstream>
#include <vulkan/vulkan.h>
#include <shaderc/shaderc.hpp>

/* Qwen3.6-35B-A3B UD-IQ2_XXS, single-token Vulkan inference.
   Linux build:
   g++ -O3 -DNDEBUG -std=c++17 qwen36_vulkan_stream.cpp -o runq36_vk \
       $(pkg-config --cflags --libs vulkan shaderc)
   Keep qwen36_iq_tables.glsl beside the executable (or set QWEN36_SHADER_DIR). */

#if defined _WIN32
    #include <io.h>
    #include <windows.h>
    #define fseeko _fseeki64
    #define ftello _ftelli64
#else
    #include <unistd.h>
    #include <sys/mman.h>
    #include <sys/stat.h>
#endif

// ----------------------------------------------------------------------------
// Constants

#define PROMPT_BUFFER_SIZE 32768

#define GGUF_MAGIC 0x46554747
#define GGML_TYPE_F32 0
#define GGML_TYPE_F16 1
#define GGML_TYPE_Q4_K 12
#define GGML_TYPE_Q5_K 13
#define GGML_TYPE_Q6_K 14
#define GGML_TYPE_IQ2_XXS 16
#define GGML_TYPE_IQ3_S 21
#define GGML_TYPE_IQ2_S 22

#define QK_K 256
#define Q4_K_BLOCK_SIZE 144
#define Q5_K_BLOCK_SIZE 176
#define Q6_K_BLOCK_SIZE 210
#define IQ2_XXS_BLOCK_SIZE 66
#define IQ2_S_BLOCK_SIZE 82
#define IQ3_S_BLOCK_SIZE 110

// ----------------------------------------------------------------------------
// Tokenizer definitions

typedef struct { int dummy; } Tokenizer;
static std::vector<std::string> vocab;
static std::unordered_map<std::string, int> vocab_map;
static std::vector<std::pair<std::string, std::string>> merge_rules;
static std::vector<std::string> gguf_tokens;
static std::vector<std::string> gguf_merges;

unsigned int byte_to_unicode[256];
char unicode_bytes[256][5];
static std::unordered_map<std::string, int> unicode_to_byte_map;

const char* special_tokens[] = {
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>"
};

int num_special_tokens = sizeof(special_tokens) / sizeof(special_tokens[0]);
int special_token_ids[4] = {-1, -1, -1, -1};

int im_end_id = -1;
int endoftext_id = -1;

void init_byte_unicode_map() {
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255))
            byte_to_unicode[b] = b;
        else
            byte_to_unicode[b] = 256 + n++;

        uint32_t cp = byte_to_unicode[b];
        if (cp < 128) {
            unicode_bytes[b][0] = cp; unicode_bytes[b][1] = '\0';
        } else if (cp < 2048) {
            unicode_bytes[b][0] = 0xC0 | (cp >> 6);
            unicode_bytes[b][1] = 0x80 | (cp & 0x3F);
            unicode_bytes[b][2] = '\0';
        } else {
            unicode_bytes[b][0] = 0xE0 | (cp >> 12);
            unicode_bytes[b][1] = 0x80 | ((cp >> 6) & 0x3F);
            unicode_bytes[b][2] = 0x80 | (cp & 0x3F);
            unicode_bytes[b][3] = '\0';
        }
        unicode_to_byte_map[std::string(unicode_bytes[b])] = b;
    }
}

int match_special_token(const char* str, int* match_len) {
    for (int i = 0; i < num_special_tokens; i++) {
        const char* tok = special_tokens[i];
        int len = strlen(tok);
        if (strncmp(str, tok, len) == 0 && special_token_ids[i] != -1) {
            *match_len = len;
            return special_token_ids[i];
        }
    }
    return -1;
}

char* decode_token_id(int token_id) {
    if (token_id < 0 || token_id >= (int)vocab.size()) return strdup("");
    const char* encoded = vocab[token_id].c_str();
    size_t encoded_len = strlen(encoded);
    char* out = (char*)malloc(encoded_len * 4 + 1);
    if (!out) throw std::bad_alloc();
    int rlen = 0;

    for (int i = 0; encoded[i]; ) {
        int matched = 0;
        for (int len = 1; len <= 3 && encoded[i + len - 1]; len++) {
            char utf8[5] = {0};
            strncpy(utf8, &encoded[i], len);
            auto it = unicode_to_byte_map.find(utf8);
            if (it != unicode_to_byte_map.end()) {
                out[rlen++] = (char)it->second;
                i += len; matched = 1; break;
            }
        }
        if (!matched) {
            unsigned char c = encoded[i];
            int utf8_len = 0;
            if ((c & 0x80) == 0x00) utf8_len = 1;
            else if ((c & 0xE0) == 0xC0) utf8_len = 2;
            else if ((c & 0xF0) == 0xE0) utf8_len = 3;
            else if ((c & 0xF8) == 0xF0) utf8_len = 4;
            if (utf8_len > 1) {
                for (int j = 0; j < utf8_len && encoded[i]; j++) out[rlen++] = encoded[i++];
            } else {
                out[rlen++] = encoded[i++];
            }
        }
    }
    out[rlen] = '\0';
    return out;
}

void build_tokenizer(Tokenizer* t) {
    (void)t;
    if (gguf_tokens.empty() || gguf_merges.empty()) {
        throw std::runtime_error("GGUF is missing tokenizer.ggml.tokens or tokenizer.ggml.merges");
    }
    vocab = std::move(gguf_tokens);
    vocab_map.reserve(vocab.size() * 2);
    for (int i = 0; i < (int)vocab.size(); ++i) vocab_map.emplace(vocab[i], i);
    merge_rules.reserve(gguf_merges.size());
    for (const std::string& merge : gguf_merges) {
        size_t split = merge.find(' ');
        if (split != std::string::npos) merge_rules.emplace_back(merge.substr(0, split), merge.substr(split + 1));
    }
    gguf_merges.clear(); gguf_merges.shrink_to_fit();
    init_byte_unicode_map();

    for (int j = 0; j < (int)vocab.size(); j++) {
        if (vocab[j] == "<|im_end|>") im_end_id = j;
        if (vocab[j] == "<|endoftext|>") endoftext_id = j;
        for (int i = 0; i < num_special_tokens; i++) {
            if (vocab[j] == special_tokens[i]) special_token_ids[i] = j;
        }
    }
    fprintf(stderr, "Tokenizer loaded from GGUF: %zu tokens, %zu merges\n", vocab.size(), merge_rules.size());
}

void encode(Tokenizer* t, char* rendered_prompt, int* prompt_tokens, int* num_prompt_tokens, int multi_turn) {
    (void)t;
    (void)multi_turn;
    if (rendered_prompt == NULL) { fprintf(stderr, "cannot encode NULL text\n"); exit(EXIT_FAILURE); }

    int max_chars = strlen(rendered_prompt) + 1;
    if (max_chars == 1) { *num_prompt_tokens = 0; return; }

    static std::unordered_map<uint64_t, int> id_pair_rank;
    static std::unordered_map<int, int> rank_to_merged_id;
    static bool id_merge_map_built = false;

    if (!id_merge_map_built) {
        for (int i = 0; i < (int)merge_rules.size(); i++) {
            const std::string& left = merge_rules[i].first;
            const std::string& right = merge_rules[i].second;
            auto it_l = vocab_map.find(left);
            auto it_r = vocab_map.find(right);
            auto it_m = vocab_map.find(left + right);
            if (it_l != vocab_map.end() && it_r != vocab_map.end() && it_m != vocab_map.end()) {
                uint64_t key = ((uint64_t)it_l->second << 32) | (uint64_t)it_r->second;
                id_pair_rank[key] = i;
                rank_to_merged_id[i] = it_m->second;
            }
        }
        id_merge_map_built = true;
    }

    struct BPENode { int id; int prev; int next; bool active; bool is_special; };
    std::vector<BPENode> nodes;
    nodes.reserve(max_chars);

    auto make_key = [](int a, int b) -> uint64_t { return ((uint64_t)a << 32) | (uint64_t)b; };

    const char* p = rendered_prompt;
    int last = -1;

    while (*p) {
        int match_len = 0;
        int special_id = match_special_token(p, &match_len);
        int new_id; bool is_spec;

        if (special_id >= 0) {
            new_id = special_id; is_spec = true; p += match_len;
        } else {
            unsigned char b = *p++;
            auto it = vocab_map.find(std::string(unicode_bytes[b]));
            if (it == vocab_map.end()) continue;
            new_id = it->second; is_spec = false;
        }

        int idx = (int)nodes.size();
        nodes.push_back({new_id, last, -1, true, is_spec});
        if (last >= 0) nodes[last].next = idx;
        last = idx;
    }

    if (nodes.empty()) { *num_prompt_tokens = 0; return; }

    auto pair_rank = [&](int left_pos) -> int {
        if (left_pos < 0 || !nodes[left_pos].active) return INT_MAX;
        int rp = nodes[left_pos].next;
        if (rp < 0 || !nodes[rp].active) return INT_MAX;
        if (nodes[left_pos].is_special || nodes[rp].is_special) return INT_MAX;
        uint64_t key = make_key(nodes[left_pos].id, nodes[rp].id);
        auto it = id_pair_rank.find(key);
        return (it == id_pair_rank.end()) ? INT_MAX : it->second;
    };

    typedef std::pair<int, int> PQEntry;
    std::priority_queue<PQEntry, std::vector<PQEntry>, std::greater<PQEntry>> pq;

    for (int i = 0; i < (int)nodes.size(); i++) {
        int r = pair_rank(i);
        if (r != INT_MAX) pq.push(PQEntry(r, i));
    }

    while (!pq.empty()) {
        PQEntry top = pq.top(); pq.pop();
        int rank = top.first; int pos = top.second;
        if (!nodes[pos].active) continue;
        int rp = nodes[pos].next;
        if (rp < 0 || !nodes[rp].active) continue;
        if (nodes[pos].is_special || nodes[rp].is_special) continue;
        uint64_t key = make_key(nodes[pos].id, nodes[rp].id);
        auto it = id_pair_rank.find(key);
        if (it == id_pair_rank.end() || it->second != rank) continue;

        int merged_id = rank_to_merged_id[rank];
        nodes[pos].id = merged_id;
        nodes[rp].active = false;
        int after = nodes[rp].next;
        nodes[pos].next = after;
        if (after >= 0) nodes[after].prev = pos;

        { int r = pair_rank(pos); if (r != INT_MAX) pq.push(PQEntry(r, pos)); }
        { int pp = nodes[pos].prev; if (pp >= 0) { int r = pair_rank(pp); if (r != INT_MAX) pq.push(PQEntry(r, pp)); } }
    }

    int count = 0;
    for (int i = 0; i >= 0 && i < (int)nodes.size(); i = nodes[i].next) {
        if (nodes[i].active) prompt_tokens[count++] = nodes[i].id;
    }
    *num_prompt_tokens = count;
}

// ----------------------------------------------------------------------------
// Vulkan Compute Wrapper

struct VulkanBuffer {
    VkBuffer handle = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
    VkDeviceSize descriptorOffset = 0;
    VkDeviceSize descriptorRange = 0;
    VkMemoryPropertyFlags properties = 0;
    bool owns = true;
};

class VulkanCompute {
public:
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkDescriptorPool globalDescPool = VK_NULL_HANDLE;
    VkPhysicalDeviceSubgroupProperties subgroupProperties{};
    VkPhysicalDeviceSubgroupSizeControlPropertiesEXT subgroupSizeControlProperties{};
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT externalHostProperties{};
    PFN_vkGetMemoryHostPointerPropertiesEXT getHostPointerProperties = nullptr;
    VkDeviceSize minStorageBufferOffsetAlignment = 1;
    bool externalHostSupported = false;
    bool forceSubgroup32 = false;
    bool useGlobalBarriers = false;
    uint32_t matmulRowsPerWorkgroup = 32;
    
    shaderc::Compiler compiler;
    shaderc::CompileOptions options;

    struct Pipeline {
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkDescriptorSetLayout descLayout = VK_NULL_HANDLE;
        uint32_t numBindings = 0;
        uint32_t pcSize = 0;
    };

    struct DescriptorKey {
        uint64_t layout = 0;
        std::array<uint64_t, 8> buffers{};
        std::array<uint64_t, 8> offsets{};
        std::array<uint64_t, 8> ranges{};
        uint32_t count = 0;

        bool operator==(const DescriptorKey& other) const {
            return layout == other.layout && count == other.count && buffers == other.buffers &&
                   offsets == other.offsets && ranges == other.ranges;
        }
    };

    struct DescriptorKeyHash {
        size_t operator()(const DescriptorKey& key) const {
            size_t h = std::hash<uint64_t>{}(key.layout);
            h ^= std::hash<uint32_t>{}(key.count) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            for (uint32_t i = 0; i < key.count; ++i) {
                uint64_t value = key.buffers[i];
                h ^= std::hash<uint64_t>{}(value) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
                h ^= std::hash<uint64_t>{}(key.offsets[i]) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
                h ^= std::hash<uint64_t>{}(key.ranges[i]) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            }
            return h;
        }
    };

    std::unordered_map<DescriptorKey, VkDescriptorSet, DescriptorKeyHash> descriptorCache;

    template <typename T>
    static uint64_t handle_key(T handle) {
        uint64_t value = 0;
        static_assert(sizeof(T) <= sizeof(value), "Vulkan handle is unexpectedly large");
        memcpy(&value, &handle, sizeof(T));
        return value;
    }

    static void check(VkResult result, const char* what) {
        if (result != VK_SUCCESS) {
            throw std::runtime_error(std::string(what) + " failed with VkResult " + std::to_string((int)result));
        }
    }

    void init(int requestedDevice = -1) {
        options.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_2);
        options.SetOptimizationLevel(shaderc_optimization_level_performance);
        // Resource-scoped barriers are the normal path. Set the environment
        // variable to 1 only when diagnosing a synchronization problem.
        const char* globalBarrierEnv = getenv("QWEN_VK_GLOBAL_BARRIERS");
        useGlobalBarriers = globalBarrierEnv && atoi(globalBarrierEnv) != 0;

        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        createInfo.pApplicationInfo = &appInfo;
        check(vkCreateInstance(&createInfo, nullptr, &instance), "vkCreateInstance");

        uint32_t deviceCount = 0;
        vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);
        std::vector<VkPhysicalDevice> devices(deviceCount);
        vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data());
        if (deviceCount == 0) throw std::runtime_error("No Vulkan devices found");
        std::vector<VkPhysicalDevice> selectableDevices;
        for (VkPhysicalDevice candidate : devices) {
            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(candidate, &properties);
            if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                selectableDevices.push_back(candidate);
            }
        }
        // Prefer a compact index over the discrete GPUs. On a machine without a
        // discrete GPU, retain the Vulkan enumeration order as a fallback.
        if (selectableDevices.empty()) selectableDevices = devices;

        if (requestedDevice < 0) {
            if (const char* env = getenv("QWEN_VK_DEVICE")) {
                char* end = nullptr;
                long parsed = strtol(env, &end, 10);
                if (!end || *end != '\0' || parsed < 0 || parsed > INT_MAX) {
                    throw std::runtime_error("QWEN_VK_DEVICE must be a non-negative integer");
                }
                requestedDevice = (int)parsed;
            } else {
                requestedDevice = 0;
            }
        }

        fprintf(stderr, "Vulkan selectable devices (%zu):\n", selectableDevices.size());
        for (size_t i = 0; i < selectableDevices.size(); ++i) {
            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(selectableDevices[i], &properties);
            fprintf(stderr, "  [%zu] %s%s\n", i, properties.deviceName,
                    (int)i == requestedDevice ? "  <selected>" : "");
        }
        if (requestedDevice >= (int)selectableDevices.size()) {
            throw std::runtime_error("requested Vulkan GPU index " + std::to_string(requestedDevice) +
                                     " is out of range");
        }
        physicalDevice = selectableDevices[(size_t)requestedDevice];

        VkPhysicalDeviceProperties selectedProperties{};
        vkGetPhysicalDeviceProperties(physicalDevice, &selectedProperties);
        fprintf(stderr, "Vulkan device %d: %s\n", requestedDevice, selectedProperties.deviceName);

        uint32_t extensionCount = 0;
        check(vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extensionCount, nullptr),
              "vkEnumerateDeviceExtensionProperties");
        std::vector<VkExtensionProperties> extensions(extensionCount);
        check(vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extensionCount, extensions.data()),
              "vkEnumerateDeviceExtensionProperties");
        bool hasSubgroupSizeControl = false;
        for (const VkExtensionProperties& extension : extensions) {
            if (strcmp(extension.extensionName, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) == 0) {
                hasSubgroupSizeControl = true;
                break;
            }
            if (strcmp(extension.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) {
                externalHostSupported = true;
            }
        }
        // The loop above can break after finding subgroup control, so check host import separately.
        externalHostSupported = false;
        for (const VkExtensionProperties& extension : extensions) {
            if (strcmp(extension.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) externalHostSupported = true;
        }

        subgroupProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        subgroupSizeControlProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;
        externalHostProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
        subgroupProperties.pNext = hasSubgroupSizeControl ? static_cast<void*>(&subgroupSizeControlProperties) :
                                   (externalHostSupported ? static_cast<void*>(&externalHostProperties) : nullptr);
        if (hasSubgroupSizeControl && externalHostSupported) subgroupSizeControlProperties.pNext = &externalHostProperties;
        VkPhysicalDeviceProperties2 properties2{};
        properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties2.pNext = &subgroupProperties;
        vkGetPhysicalDeviceProperties2(physicalDevice, &properties2);
        minStorageBufferOffsetAlignment = properties2.properties.limits.minStorageBufferOffsetAlignment;
        if ((subgroupProperties.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0 ||
            (subgroupProperties.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) == 0 ||
            subgroupProperties.subgroupSize == 0 || subgroupProperties.subgroupSize > 256) {
            throw std::runtime_error("Compute subgroup arithmetic is required by the fast Q4 kernel");
        }
        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT subgroupSizeControlFeatures{};
        subgroupSizeControlFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
        if (hasSubgroupSizeControl) {
            VkPhysicalDeviceFeatures2 features2{};
            features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            features2.pNext = &subgroupSizeControlFeatures;
            vkGetPhysicalDeviceFeatures2(physicalDevice, &features2);
            forceSubgroup32 = subgroupSizeControlFeatures.subgroupSizeControl &&
                              subgroupSizeControlProperties.minSubgroupSize <= 32 &&
                              subgroupSizeControlProperties.maxSubgroupSize >= 32 &&
                              (subgroupSizeControlProperties.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
        }
        const char* subgroupEnv = getenv("QWEN_VK_Q4_SUBGROUP");
        if (subgroupEnv && strcmp(subgroupEnv, "default") == 0) forceSubgroup32 = false;

        uint32_t q4SubgroupSize = forceSubgroup32 ? 32u : subgroupProperties.subgroupSize;
        matmulRowsPerWorkgroup = (256u / q4SubgroupSize) * 4u;
        if (matmulRowsPerWorkgroup == 0) throw std::runtime_error("Invalid compute subgroup size");
        fprintf(stderr, "Vulkan default subgroup: %u; Q4 subgroup: %u; Q4 rows/workgroup: %u\n",
                subgroupProperties.subgroupSize, q4SubgroupSize, matmulRowsPerWorkgroup);
        fprintf(stderr, "Vulkan compute barriers: %s\n",
                useGlobalBarriers ? "global (A/B override)" : "resource-scoped");

        uint32_t queueFamilyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, nullptr);
        std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, queueFamilies.data());
        
        queueFamily = UINT32_MAX;
        for (uint32_t i = 0; i < queueFamilyCount; i++) {
            if (queueFamilies[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { queueFamily = i; break; }
        }
        if (queueFamily == UINT32_MAX) throw std::runtime_error("No compute queue family found");

        float queuePriority = 1.0f;
        VkDeviceQueueCreateInfo queueCreateInfo{};
        queueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueCreateInfo.queueFamilyIndex = queueFamily;
        queueCreateInfo.queueCount = 1;
        queueCreateInfo.pQueuePriorities = &queuePriority;

        VkDeviceCreateInfo deviceCreateInfo{};
        deviceCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        deviceCreateInfo.queueCreateInfoCount = 1;
        deviceCreateInfo.pQueueCreateInfos = &queueCreateInfo;
        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT enabledSubgroupSizeControl{};
        const char* enabledExtensions[2] = {};
        uint32_t enabledExtensionCount = 0;
        if (forceSubgroup32) {
            enabledSubgroupSizeControl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
            enabledSubgroupSizeControl.subgroupSizeControl = VK_TRUE;
            deviceCreateInfo.pNext = &enabledSubgroupSizeControl;
            enabledExtensions[enabledExtensionCount++] = VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME;
        }
        if (externalHostSupported) enabledExtensions[enabledExtensionCount++] = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
        deviceCreateInfo.enabledExtensionCount = enabledExtensionCount;
        deviceCreateInfo.ppEnabledExtensionNames = enabledExtensionCount ? enabledExtensions : nullptr;
        check(vkCreateDevice(physicalDevice, &deviceCreateInfo, nullptr, &device), "vkCreateDevice");
        if (externalHostSupported) {
            getHostPointerProperties = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
                vkGetDeviceProcAddr(device, "vkGetMemoryHostPointerPropertiesEXT"));
            externalHostSupported = getHostPointerProperties != nullptr;
        }
        vkGetDeviceQueue(device, queueFamily, 0, &queue);

        VkCommandPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.queueFamilyIndex = queueFamily;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        check(vkCreateCommandPool(device, &poolInfo, nullptr, &cmdPool), "vkCreateCommandPool");

        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = cmdPool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device, &allocInfo, &cmdBuf), "vkAllocateCommandBuffers");

        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        check(vkCreateFence(device, &fenceInfo, nullptr, &fence), "vkCreateFence");

        // Create global descriptor pool with enough capacity for all dispatches in one forward pass
        VkDescriptorPoolSize poolSize{};
        poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSize.descriptorCount = 50000;
        VkDescriptorPoolCreateInfo descPoolInfo{};
        descPoolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        descPoolInfo.poolSizeCount = 1;
        descPoolInfo.pPoolSizes = &poolSize;
        descPoolInfo.maxSets = 10000;
        check(vkCreateDescriptorPool(device, &descPoolInfo, nullptr, &globalDescPool), "vkCreateDescriptorPool");
    }

    VulkanBuffer create_buffer(VkDeviceSize size, VkMemoryPropertyFlags properties) {
        VulkanBuffer buf;
        buf.size = (size + 3) & ~3;
        buf.descriptorRange = buf.size;
        buf.properties = properties;
        if (buf.size == 0) return buf;
        
        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = buf.size;
        bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device, &bufferInfo, nullptr, &buf.handle), "vkCreateBuffer");

        VkMemoryRequirements memRequirements;
        vkGetBufferMemoryRequirements(device, buf.handle, &memRequirements);
        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = memRequirements.size;
        allocInfo.memoryTypeIndex = findMemoryType(memRequirements.memoryTypeBits, properties);
        check(vkAllocateMemory(device, &allocInfo, nullptr, &buf.memory), "vkAllocateMemory");
        check(vkBindBufferMemory(device, buf.handle, buf.memory, 0), "vkBindBufferMemory");
        if (properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
            check(vkMapMemory(device, buf.memory, 0, buf.size, 0, &buf.mapped), "vkMapMemory");
        }
        return buf;
    }

    VulkanBuffer create_device_buffer(VkDeviceSize size) {
        return create_buffer(size, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }

    VulkanBuffer create_host_buffer(VkDeviceSize size) {
        return create_buffer(size, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }

    VulkanBuffer create_external_host_buffer(void* pointer, VkDeviceSize size, const char* label = "host range") {
        if (!externalHostSupported) throw std::runtime_error("VK_EXT_external_memory_host is unavailable");
        const VkDeviceSize importAlignment = externalHostProperties.minImportedHostPointerAlignment;
        if ((reinterpret_cast<uintptr_t>(pointer) % importAlignment) != 0) {
            throw std::runtime_error(std::string(label) + " address is not aligned to minImportedHostPointerAlignment=" + std::to_string(importAlignment));
        }
        if (size == 0 || size % importAlignment != 0) {
            throw std::runtime_error(std::string(label) + " size is not a non-zero multiple of minImportedHostPointerAlignment=" + std::to_string(importAlignment));
        }

        const VkExternalMemoryHandleTypeFlagBits handleTypes[] = {
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT,
        };
        const char* handleNames[] = {"HOST_ALLOCATION", "HOST_MAPPED_FOREIGN_MEMORY"};
        std::string failures;
        for (VkExternalMemoryHandleTypeFlagBits handleType : handleTypes) {
            const size_t attempt = handleType == handleTypes[0] ? 0 : 1;
            VkMemoryHostPointerPropertiesEXT hostProps{};
            hostProps.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
            VkResult result = getHostPointerProperties(device, handleType, pointer, &hostProps);
            if (result != VK_SUCCESS) {
                failures += std::string(handleNames[attempt]) + ": vkGetMemoryHostPointerPropertiesEXT=" + std::to_string((int)result) + "; ";
                continue;
            }

            VulkanBuffer buf;
            buf.size = size;
            buf.descriptorRange = size;
            VkExternalMemoryBufferCreateInfo externalInfo{};
            externalInfo.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
            externalInfo.handleTypes = handleType;
            VkBufferCreateInfo bufferInfo{};
            bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bufferInfo.pNext = &externalInfo;
            bufferInfo.size = size;
            bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            result = vkCreateBuffer(device, &bufferInfo, nullptr, &buf.handle);
            if (result != VK_SUCCESS) {
                failures += std::string(handleNames[attempt]) + ": vkCreateBuffer=" + std::to_string((int)result) + "; ";
                continue;
            }

            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(device, buf.handle, &req);
            uint32_t compatible = req.memoryTypeBits & hostProps.memoryTypeBits;
            if (compatible == 0 || req.size > size || req.size % importAlignment != 0) {
                failures += std::string(handleNames[attempt]) + ": requirements(size=" + std::to_string(req.size) +
                            ", range=" + std::to_string(size) + ", compatibleBits=" + std::to_string(compatible) + "); ";
                vkDestroyBuffer(device, buf.handle, nullptr); buf.handle = VK_NULL_HANDLE; continue;
            }
            uint32_t memoryType = UINT32_MAX;
            for (uint32_t i = 0; i < 32; ++i) if (compatible & (1u << i)) { memoryType = i; break; }
            if (memoryType == UINT32_MAX) {
                vkDestroyBuffer(device, buf.handle, nullptr); buf.handle = VK_NULL_HANDLE; continue;
            }
            VkImportMemoryHostPointerInfoEXT importInfo{};
            importInfo.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
            importInfo.handleType = handleType;
            importInfo.pHostPointer = pointer;
            VkMemoryAllocateInfo alloc{};
            alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            alloc.pNext = &importInfo;
            alloc.allocationSize = req.size;
            alloc.memoryTypeIndex = memoryType;
            result = vkAllocateMemory(device, &alloc, nullptr, &buf.memory);
            if (result != VK_SUCCESS) {
                failures += std::string(handleNames[attempt]) + ": vkAllocateMemory=" + std::to_string((int)result) +
                            " (" + std::to_string(req.size) + " bytes); ";
                vkDestroyBuffer(device, buf.handle, nullptr);
                continue;
            }
            result = vkBindBufferMemory(device, buf.handle, buf.memory, 0);
            if (result != VK_SUCCESS) {
                failures += std::string(handleNames[attempt]) + ": vkBindBufferMemory=" + std::to_string((int)result) +
                            " (" + std::to_string(req.size) + " bytes); ";
                if (buf.memory) vkFreeMemory(device, buf.memory, nullptr);
                vkDestroyBuffer(device, buf.handle, nullptr);
                continue;
            }
            return buf;
        }
        throw std::runtime_error(std::string(label) + " import failed: " + failures);
    }

    VulkanBuffer descriptor_view(const VulkanBuffer& parent, VkDeviceSize offset, VkDeviceSize range) const {
        VulkanBuffer view;
        VkDeviceSize align = std::max<VkDeviceSize>(1, minStorageBufferOffsetAlignment);
        VkDeviceSize aligned = offset - offset % align;
        view.handle = parent.handle;
        view.size = range + (offset - aligned);
        view.descriptorOffset = aligned;
        view.descriptorRange = view.size;
        view.owns = false;
        return view;
    }

    uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties) {
        VkPhysicalDeviceMemoryProperties memProperties;
        vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProperties);
        for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
            if ((typeFilter & (1 << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) == properties) return i;
        }
        throw std::runtime_error("Failed to find suitable memory type");
    }

    void destroy_buffer(VulkanBuffer& buf) {
        if (!buf.owns) { buf = {}; return; }
        if (buf.mapped) vkUnmapMemory(device, buf.memory);
        if (buf.handle) vkDestroyBuffer(device, buf.handle, nullptr);
        if (buf.memory) vkFreeMemory(device, buf.memory, nullptr);
        buf = {};
    }

    void upload_buffer(VulkanBuffer& destination, const void* source, VkDeviceSize bytes, VkDeviceSize destinationOffset = 0) {
        if (destinationOffset + bytes > destination.size) throw std::runtime_error("upload_buffer range exceeds destination");
        VulkanBuffer staging = create_host_buffer(bytes);
        memcpy(staging.mapped, source, (size_t)bytes);

        upload_staging_buffer(destination, staging, bytes, destinationOffset);
        destroy_buffer(staging);
    }

    // Copy a populated, coherent host buffer into an existing device buffer.
    // The caller may reuse the staging allocation across many chunks.
    void upload_staging_buffer(VulkanBuffer& destination, VulkanBuffer& staging,
                               VkDeviceSize bytes, VkDeviceSize destinationOffset = 0) {
        if (!staging.mapped || !(staging.properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            throw std::runtime_error("upload_staging_buffer requires a mapped host buffer");
        }
        if (bytes > staging.size || destinationOffset + bytes > destination.size) {
            throw std::runtime_error("upload_staging_buffer range exceeds a buffer");
        }

        begin_commands();
        VkBufferCopy copy{};
        copy.srcOffset = 0;
        copy.dstOffset = destinationOffset;
        copy.size = bytes;
        vkCmdCopyBuffer(cmdBuf, staging.handle, destination.handle, 1, &copy);
        VkMemoryBarrier toCompute{};
        toCompute.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        toCompute.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        toCompute.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmdBuf,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
            1, &toCompute, 0, nullptr, 0, nullptr);
        end_commands();
        submit_and_wait();
    }

    void download_buffer(VulkanBuffer& source, void* destination, VkDeviceSize bytes, VkDeviceSize sourceOffset = 0) {
        if (sourceOffset + bytes > source.size) throw std::runtime_error("download_buffer range exceeds source");
        VulkanBuffer staging = create_host_buffer(bytes);

        begin_commands();
        VkMemoryBarrier beforeCopy{};
        beforeCopy.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        beforeCopy.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        beforeCopy.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmdBuf,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
            1, &beforeCopy, 0, nullptr, 0, nullptr);

        VkBufferCopy copy{};
        copy.srcOffset = sourceOffset;
        copy.dstOffset = 0;
        copy.size = bytes;
        vkCmdCopyBuffer(cmdBuf, source.handle, staging.handle, 1, &copy);

        VkMemoryBarrier toHost{};
        toHost.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        toHost.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        toHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmdBuf,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
            1, &toHost, 0, nullptr, 0, nullptr);
        end_commands();
        submit_and_wait();
        memcpy(destination, staging.mapped, (size_t)bytes);
        destroy_buffer(staging);
    }

    void clear_buffer(VulkanBuffer& destination) {
        begin_commands();
        vkCmdFillBuffer(cmdBuf, destination.handle, 0, destination.size, 0);
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmdBuf,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
            1, &barrier, 0, nullptr, 0, nullptr);
        end_commands();
        submit_and_wait();
    }

    Pipeline create_pipeline(const char* glsl, uint32_t pcSize, uint32_t numBindings,
                             uint32_t requiredSubgroupSize = 0) {
        Pipeline pipe;
        pipe.numBindings = numBindings;
        pipe.pcSize = pcSize;

        shaderc::SpvCompilationResult result = compiler.CompileGlslToSpv(glsl, shaderc_glsl_compute_shader, "main", options);
        if (result.GetCompilationStatus() != shaderc_compilation_status_success) {
            throw std::runtime_error(result.GetErrorMessage());
        }
        std::vector<uint32_t> spirv(result.cbegin(), result.cend());

        VkShaderModuleCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        createInfo.codeSize = spirv.size() * sizeof(uint32_t);
        createInfo.pCode = spirv.data();
        VkShaderModule shaderModule = VK_NULL_HANDLE;
        check(vkCreateShaderModule(device, &createInfo, nullptr, &shaderModule), "vkCreateShaderModule");

        std::vector<VkDescriptorSetLayoutBinding> bindings(numBindings);
        for (uint32_t i = 0; i < numBindings; i++) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.bindingCount = numBindings;
        layoutInfo.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &pipe.descLayout), "vkCreateDescriptorSetLayout");

        VkPushConstantRange pushRange{};
        pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pushRange.offset = 0;
        pushRange.size = pcSize;
        VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
        pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &pipe.descLayout;
        if (pcSize > 0) {
            pipelineLayoutInfo.pushConstantRangeCount = 1;
            pipelineLayoutInfo.pPushConstantRanges = &pushRange;
        }
        check(vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &pipe.layout), "vkCreatePipelineLayout");

        VkPipelineShaderStageCreateInfo shaderStage{};
        shaderStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        shaderStage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        shaderStage.module = shaderModule;
        shaderStage.pName = "main";
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT requiredSubgroup{};
        if (requiredSubgroupSize != 0) {
            requiredSubgroup.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT;
            requiredSubgroup.requiredSubgroupSize = requiredSubgroupSize;
            shaderStage.pNext = &requiredSubgroup;
        }
        VkComputePipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipelineInfo.stage = shaderStage;
        pipelineInfo.layout = pipe.layout;
        check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipe.pipeline), "vkCreateComputePipelines");
        vkDestroyShaderModule(device, shaderModule, nullptr);

        return pipe;
    }

    void destroy_pipeline(Pipeline& pipe) {
        if (pipe.pipeline) vkDestroyPipeline(device, pipe.pipeline, nullptr);
        if (pipe.layout) vkDestroyPipelineLayout(device, pipe.layout, nullptr);
        if (pipe.descLayout) vkDestroyDescriptorSetLayout(device, pipe.descLayout, nullptr);
    }

    void begin_commands() {
        check(vkResetCommandBuffer(cmdBuf, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cmdBuf, &beginInfo), "vkBeginCommandBuffer");
    }

    VkDescriptorSet get_descriptor_set(Pipeline& pipe, std::initializer_list<VulkanBuffer*> buffers) {
        if (buffers.size() != pipe.numBindings) throw std::runtime_error("Descriptor buffer count does not match pipeline layout");
        if (buffers.size() > 8) throw std::runtime_error("Descriptor buffer count exceeds the fixed cache key capacity");

        DescriptorKey key;
        key.layout = handle_key(pipe.descLayout);
        key.count = (uint32_t)buffers.size();
        uint32_t keyIndex = 0;
        for (VulkanBuffer* buffer : buffers) {
            key.buffers[keyIndex] = handle_key(buffer->handle);
            key.offsets[keyIndex] = buffer->descriptorOffset;
            key.ranges[keyIndex] = buffer->descriptorRange ? buffer->descriptorRange : buffer->size;
            ++keyIndex;
        }

        auto found = descriptorCache.find(key);
        if (found != descriptorCache.end()) return found->second;

        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = globalDescPool;
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts = &pipe.descLayout;
        VkDescriptorSet descSet = VK_NULL_HANDLE;
        check(vkAllocateDescriptorSets(device, &allocInfo, &descSet), "vkAllocateDescriptorSets");

        std::array<VkDescriptorBufferInfo, 8> bufferInfos{};
        std::array<VkWriteDescriptorSet, 8> writes{};
        size_t i = 0;
        for (VulkanBuffer* buffer : buffers) {
            bufferInfos[i].buffer = buffer->handle;
            bufferInfos[i].offset = buffer->descriptorOffset;
            bufferInfos[i].range = buffer->descriptorRange ? buffer->descriptorRange : buffer->size;

            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = descSet;
            writes[i].dstBinding = (uint32_t)i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &bufferInfos[i];
            ++i;
        }
        vkUpdateDescriptorSets(device, (uint32_t)buffers.size(), writes.data(), 0, nullptr);
        descriptorCache.emplace(key, descSet);
        return descSet;
    }

    void dispatch(Pipeline& pipe, std::initializer_list<VulkanBuffer*> buffers,
                  const void* pushConstants, uint32_t pcSize,
                  uint32_t gx, uint32_t gy, uint32_t gz) {
        if (pcSize != pipe.pcSize) throw std::runtime_error("Push constant size does not match pipeline layout");
        VkDescriptorSet descSet = get_descriptor_set(pipe, buffers);
        vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        vkCmdBindDescriptorSets(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &descSet, 0, nullptr);
        if (pcSize > 0) vkCmdPushConstants(cmdBuf, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize, pushConstants);
        vkCmdDispatch(cmdBuf, gx, gy, gz);
    }

    void compute_barrier(std::initializer_list<VulkanBuffer*> buffers) {
        if (buffers.size() == 0 || buffers.size() > 8) {
            throw std::runtime_error("Invalid resource-scoped barrier buffer count");
        }
        if (useGlobalBarriers) {
            VkMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmdBuf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &barrier, 0, nullptr, 0, nullptr);
            return;
        }
        std::array<VkBufferMemoryBarrier, 8> barriers{};
        uint32_t i = 0;
        for (VulkanBuffer* buffer : buffers) {
            barriers[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barriers[i].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barriers[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[i].buffer = buffer->handle;
            barriers[i].offset = 0;
            barriers[i].size = VK_WHOLE_SIZE;
            ++i;
        }
        vkCmdPipelineBarrier(cmdBuf,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 0, nullptr, (uint32_t)buffers.size(), barriers.data(), 0, nullptr);
    }

    void compute_to_host_barrier(VulkanBuffer& buffer) {
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = buffer.handle;
        barrier.offset = 0;
        barrier.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cmdBuf,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT,
            0, 0, nullptr, 1, &barrier, 0, nullptr);
    }

    void host_to_transfer_barrier(std::initializer_list<VulkanBuffer*> buffers) {
        std::array<VkBufferMemoryBarrier, 8> barriers{};
        uint32_t i = 0;
        for (VulkanBuffer* buffer : buffers) {
            barriers[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barriers[i].srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
            barriers[i].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[i].buffer = buffer->handle;
            barriers[i].offset = 0;
            barriers[i].size = VK_WHOLE_SIZE;
            ++i;
        }
        vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, i, barriers.data(), 0, nullptr);
    }

    void host_to_compute_barrier(VulkanBuffer& buffer) {
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = buffer.handle;
        barrier.offset = 0;
        barrier.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 1, &barrier, 0, nullptr);
    }

    void copy_buffer_recorded(VulkanBuffer& source, VulkanBuffer& destination, VkDeviceSize bytes) {
        if (bytes > source.size || bytes > destination.size) {
            throw std::runtime_error("copy_buffer_recorded range exceeds buffer");
        }
        VkBufferCopy copy{};
        copy.size = bytes;
        vkCmdCopyBuffer(cmdBuf, source.handle, destination.handle, 1, &copy);
    }

    void transfer_to_compute_barrier(std::initializer_list<VulkanBuffer*> buffers) {
        std::array<VkBufferMemoryBarrier, 8> barriers{};
        uint32_t i = 0;
        for (VulkanBuffer* buffer : buffers) {
            barriers[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barriers[i].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barriers[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[i].buffer = buffer->handle;
            barriers[i].offset = 0;
            barriers[i].size = VK_WHOLE_SIZE;
            ++i;
        }
        vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, i, barriers.data(), 0, nullptr);
    }

    uint32_t matmul_groups(uint32_t rows) const {
        return (rows + matmulRowsPerWorkgroup - 1) / matmulRowsPerWorkgroup;
    }

    void end_commands() { check(vkEndCommandBuffer(cmdBuf), "vkEndCommandBuffer"); }

    void submit_and_wait(const char* progressLabel = nullptr) {
        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &cmdBuf;
        check(vkQueueSubmit(queue, 1, &submitInfo, fence), "vkQueueSubmit");
        // An infinite wait made a slow shader, a GPU fault, and a deadlock look
        // identical. Poll only when a label was supplied so normal uploads stay
        // quiet, while first-token diagnostics remain visible.
        if (progressLabel) {
            uint64_t elapsedSeconds = 0;
            for (;;) {
                VkResult result = vkWaitForFences(device, 1, &fence, VK_TRUE, 1000000000ull);
                if (result == VK_SUCCESS) break;
                if (result != VK_TIMEOUT) check(result, "vkWaitForFences");
                ++elapsedSeconds;
                if (elapsedSeconds == 1 || elapsedSeconds % 5 == 0) {
                    fprintf(stderr, "\r[GPU] %s: still running (%llus)", progressLabel,
                            (unsigned long long)elapsedSeconds);
                    fflush(stderr);
                }
            }
            if (elapsedSeconds) {
                fprintf(stderr, "\r[GPU] %s: complete after %llus          \n", progressLabel,
                        (unsigned long long)elapsedSeconds);
            }
        } else {
            check(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
        }
        check(vkResetFences(device, 1, &fence), "vkResetFences");
    }

    ~VulkanCompute() {
        if (device) vkDeviceWaitIdle(device);
        if (globalDescPool) vkDestroyDescriptorPool(device, globalDescPool, nullptr);
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (cmdBuf) vkFreeCommandBuffers(device, cmdPool, 1, &cmdBuf);
        if (cmdPool) vkDestroyCommandPool(device, cmdPool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};

VulkanCompute vk;

// ----------------------------------------------------------------------------
// GLSL Compute Shaders


const char* glsl_rmsnorm = R"(
#version 450
layout(local_size_x = 1024) in;
layout(set=0, binding=0) buffer O { float o[]; };
layout(set=0, binding=1) buffer X { float x[]; };
layout(set=0, binding=2) buffer W { float weight[]; };
layout(push_constant) uniform PC { int size; int elementsPerThread; int weight_offset; int in_offset; int out_offset; };
shared float sdata[1024];
void main() {
    int tid = int(gl_LocalInvocationID.x);
    float ss = 0.0;
    for(int i=0; i<elementsPerThread; i++) { int j = tid + i * 1024; if(j < size) ss += x[in_offset + j] * x[in_offset + j]; }
    sdata[tid] = ss; barrier();
    for(int s=512; s>0; s>>=1) { if(tid < s) sdata[tid] += sdata[tid+s]; barrier(); }
    if(tid == 0) { ss = sdata[0] / float(size) + 1e-6; sdata[0] = 1.0 / sqrt(ss); }
    barrier(); ss = sdata[0];
    for(int i=0; i<elementsPerThread; i++) { int j = tid + i * 1024; if(j < size) o[out_offset + j] = weight[weight_offset + j] * (ss * x[in_offset + j]); }
}
)";

const char* glsl_rmsnorm_multihead = R"(
#version 450
layout(local_size_x = 128) in;
layout(set=0, binding=0) buffer O { float o[]; };
layout(set=0, binding=1) buffer X { float x[]; };
layout(set=0, binding=2) buffer W { float weight[]; };
layout(push_constant) uniform PC {
    int head_dim; int elementsPerThread; int n_heads; int weight_offset;
    int in_offset; int out_offset; int pos; float theta_base;
};
shared float sdata[128];
void main() {
    int head = int(gl_WorkGroupID.x);
    if (head >= n_heads) return;
    int tid = int(gl_LocalInvocationID.x);
    int base_in = in_offset + head * head_dim;
    int base_out = out_offset + head * head_dim;
    float ss = 0.0;
    for(int i=0; i<elementsPerThread; i++) { int j = tid + i * 128; if(j < head_dim) ss += x[base_in + j] * x[base_in + j]; }
    sdata[tid] = ss; barrier();
    for(int s=64; s>0; s>>=1) { if(tid < s) sdata[tid] += sdata[tid+s]; barrier(); }
    if(tid == 0) { ss = sdata[0] / float(head_dim) + 1e-6; sdata[0] = 1.0 / sqrt(ss); }
    barrier(); ss = sdata[0];
    for(int i=0; i<elementsPerThread; i++) { int j = tid + i * 128; if(j < head_dim) o[base_out + j] = weight[weight_offset + j] * (ss * x[base_in + j]); }
    memoryBarrierBuffer();
    barrier();
    int half_dim = head_dim / 2;
    for (int i = tid; i < half_dim; i += 128) {
        float freq = 1.0 / pow(theta_base, float(i) / float(half_dim));
        float fcr = cos(float(pos) * freq);
        float fci = sin(float(pos) * freq);
        float xv = o[base_out + i];
        float yv = o[base_out + i + half_dim];
        o[base_out + i] = xv * fcr - yv * fci;
        o[base_out + i + half_dim] = xv * fci + yv * fcr;
    }
}
)";

const char* glsl_attention = R"(
#version 450
layout(local_size_x = 1024) in;
layout(set=0, binding=0) buffer SQ { float sq[]; };
layout(set=0, binding=1) buffer SATT { float satt[]; };
layout(set=0, binding=2) buffer SXB { float sxb[]; };
layout(set=0, binding=3) buffer KCACHE { float key_cache[]; };
layout(set=0, binding=4) buffer VCACHE { float value_cache[]; };
layout(push_constant) uniform PC { int pos; int seq_len; int kv_dim; int kv_mul; int head_size; int loff; };
shared float s_query[128];
shared float sdata[1024];
void main() {
    int h = int(gl_WorkGroupID.x);
    int tid = int(gl_LocalInvocationID.x);
    int step = 1024;
    int kv_head = h / kv_mul;
    float scale = 1.0 / sqrt(float(head_size));
    if (tid < head_size) s_query[tid] = sq[h * head_size + tid];
    barrier();
    for (int t = tid; t <= pos; t += step) {
        float score = 0.0;
        for (int i = 0; i < head_size; i++) score += s_query[i] * key_cache[loff + kv_head * head_size + t * kv_dim + i];
        satt[h * seq_len + t] = score * scale;
    }
    barrier();
    int size = pos + 1;
    float max_val = (tid < size) ? satt[h * seq_len + tid] : -1.0/0.0;
    for (int i = tid + step; i < size; i += step) max_val = max(max_val, satt[h * seq_len + i]);
    sdata[tid] = max_val; barrier();
    for (int stride = 512; stride > 0; stride >>= 1) { if (tid < stride) sdata[tid] = max(sdata[tid], sdata[tid + stride]); barrier(); }
    max_val = sdata[0];
    float sum = 0.0;
    for (int i = tid; i < size; i += step) { float val = exp(satt[h * seq_len + i] - max_val); satt[h * seq_len + i] = val; sum += val; }
    sdata[tid] = sum; barrier();
    for (int stride = 512; stride > 0; stride >>= 1) { if (tid < stride) sdata[tid] += sdata[tid + stride]; barrier(); }
    sum = sdata[0]; float inv_sum = 1.0 / sum;
    for (int i = tid; i < size; i += step) satt[h * seq_len + i] *= inv_sum;
    barrier();
    for (int i = tid; i < head_size; i += step) {
        float val = 0.0;
        for (int t = 0; t <= pos; t++) val += satt[h * seq_len + t] * value_cache[loff + kv_head * head_size + t * kv_dim + i];
        sxb[h * head_size + i] = val;
    }
}
)";

const char* glsl_rope = R"(
#version 450
layout(local_size_x = 64) in;
layout(set=0, binding=0) buffer T { float tensor[]; };
layout(push_constant) uniform PC { int pos; int head_dim; int kv_dim; int att_head_dim; int n_heads; float theta_base; int tensor_offset; };
void main() {
    int head = int(gl_WorkGroupID.x);
    if (head >= n_heads) return;
    int half_dim = head_dim / 2;
    int base = tensor_offset + head * head_dim;
    for (int i = int(gl_LocalInvocationID.x); i < half_dim; i += 64) {
        float freq = 1.0 / pow(theta_base, float(i) / float(half_dim));
        float fcr = cos(pos * freq); float fci = sin(pos * freq);
        float x = tensor[base + i];
        float y = tensor[base + i + half_dim];
        tensor[base + i] = x * fcr - y * fci;
        tensor[base + i + half_dim] = x * fci + y * fcr;
    }
}
)";

const char* glsl_silu = R"(
#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer HB { float shb[]; };
layout(set=0, binding=1) buffer HB2 { float shb2[]; };
layout(push_constant) uniform PC { int hidden_dim; };
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i < hidden_dim) { float val = shb[i]; val *= (1.0 / (1.0 + exp(-val))); shb2[i] = val * shb2[i]; }
}
)";

const char* glsl_accum = R"(
#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer A { float a[]; };
layout(set=0, binding=1) buffer B { float b[]; };
layout(push_constant) uniform PC { int size; };
void main() { int i = int(gl_GlobalInvocationID.x); if (i < size) a[i] += b[i]; }
)";

const char* glsl_accum_rmsnorm = R"(
#version 450
layout(local_size_x = 1024) in;
layout(set=0, binding=0) buffer X { float x[]; };
layout(set=0, binding=1) buffer XB { float xb[]; };
layout(set=0, binding=2) readonly buffer W { float weight[]; };
layout(push_constant) uniform PC { int size; int elementsPerThread; int weight_offset; };
shared float sdata[1024];
void main() {
    int tid = int(gl_LocalInvocationID.x);
    float ss = 0.0;
    for (int i = 0; i < elementsPerThread; ++i) {
        int j = tid + i * 1024;
        if (j < size) {
            float value = x[j] + xb[j];
            x[j] = value;
            ss += value * value;
        }
    }
    memoryBarrierBuffer();
    sdata[tid] = ss;
    barrier();
    for (int stride = 512; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        barrier();
    }
    if (tid == 0) sdata[0] = inversesqrt(sdata[0] / float(size) + 1e-6);
    barrier();
    float scale = sdata[0];
    for (int i = 0; i < elementsPerThread; ++i) {
        int j = tid + i * 1024;
        if (j < size) xb[j] = weight[weight_offset + j] * (scale * x[j]);
    }
}
)";

const char* glsl_matmul_q4 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer OutBuf { float out_buf[]; };
layout(set=0, binding=1) readonly buffer InBuf { float in_buf[]; };
layout(set=0, binding=2) readonly buffer WBuf { uint w[]; };
layout(push_constant) uniform PC { int k; int n; int accum; int out_offset; };
shared float s_in[32 * 33];

uint load_u32_unaligned(int byte_offset) {
    int word = byte_offset >> 2;
    int shift = (byte_offset & 3) * 8;
    uint lo = w[word];
    if (shift == 0) return lo;
    return (lo >> shift) | (w[word + 1] << (32 - shift));
}

float q4_dot(int block_offset, float values[32]) {
    float scale = unpackHalf2x16(load_u32_unaligned(block_offset)).x;
    int quant_offset = block_offset + 2;
    uint packed[4];
    packed[0] = load_u32_unaligned(quant_offset);
    packed[1] = load_u32_unaligned(quant_offset + 4);
    packed[2] = load_u32_unaligned(quant_offset + 8);
    packed[3] = load_u32_unaligned(quant_offset + 12);
    float sum = 0.0;
    for (int j = 0; j < 16; ++j) {
        uint v = (packed[j >> 2] >> ((j & 3) * 8)) & 0xFFu;
        sum += float(int(v & 0xFu) - 8) * values[j];
        sum += float(int(v >> 4) - 8) * values[j + 16];
    }
    return sum * scale;
}

void main() {
    int lane = int(gl_SubgroupInvocationID);
    int local_id = int(gl_LocalInvocationID.x);
    int subgroup_id = int(gl_SubgroupID);
    int subgroups_per_workgroup = int(gl_NumSubgroups);
    int base_row = int(gl_WorkGroupID.x) * subgroups_per_workgroup * 4 + subgroup_id * 4;
    int num_blocks = k >> 5;
    float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    int off0 = base_row < n ? base_row * num_blocks * 18 : -1;
    int off1 = base_row + 1 < n ? (base_row + 1) * num_blocks * 18 : -1;
    int off2 = base_row + 2 < n ? (base_row + 2) * num_blocks * 18 : -1;
    int off3 = base_row + 3 < n ? (base_row + 3) * num_blocks * 18 : -1;

    // Stage each input chunk once per workgroup. Every subgroup consumes the
    // same input blocks for a different group of output rows.
    for (int b_base = 0; b_base < num_blocks; b_base += 32) {
        int chunk_blocks = min(32, num_blocks - b_base);
        int chunk_elements = chunk_blocks * 32;
        for (int e = local_id; e < chunk_elements; e += 256) {
            int shared_block = e >> 5;
            int j = e & 31;
            s_in[shared_block * 33 + j] = in_buf[b_base * 32 + e];
        }
        barrier();

        if (lane < chunk_blocks) {
            int b = b_base + lane;
            float in_vals[32];
            int shared_offset = lane * 33;
            for (int j = 0; j < 32; ++j) in_vals[j] = s_in[shared_offset + j];

            if (off0 >= 0) acc0 += q4_dot(off0 + b * 18, in_vals);
            if (off1 >= 0) acc1 += q4_dot(off1 + b * 18, in_vals);
            if (off2 >= 0) acc2 += q4_dot(off2 + b * 18, in_vals);
            if (off3 >= 0) acc3 += q4_dot(off3 + b * 18, in_vals);
        }
        barrier();
    }

    float sum0 = subgroupAdd(acc0);
    float sum1 = subgroupAdd(acc1);
    float sum2 = subgroupAdd(acc2);
    float sum3 = subgroupAdd(acc3);

    if (subgroupElect()) {
        if (base_row < n)     out_buf[out_offset + base_row]     = accum == 1 ? out_buf[out_offset + base_row]     + sum0 : sum0;
        if (base_row + 1 < n) out_buf[out_offset + base_row + 1] = accum == 1 ? out_buf[out_offset + base_row + 1] + sum1 : sum1;
        if (base_row + 2 < n) out_buf[out_offset + base_row + 2] = accum == 1 ? out_buf[out_offset + base_row + 2] + sum2 : sum2;
        if (base_row + 3 < n) out_buf[out_offset + base_row + 3] = accum == 1 ? out_buf[out_offset + base_row + 3] + sum3 : sum3;
    }
}
)";

const char* glsl_softmax = R"(
#version 450
layout(local_size_x = 1024) in;
layout(set=0, binding=0) readonly buffer Logits { float logits[]; };
layout(set=0, binding=1) buffer Probs { float probs[]; };
layout(push_constant) uniform PC { int n; float temperature; };
shared float sdata[1024];
void main() {
    int tid = int(gl_LocalInvocationID.x);
    float max_value = -1.0 / 0.0;
    for (int i = tid; i < n; i += 1024) max_value = max(max_value, logits[i] / temperature);
    sdata[tid] = max_value;
    barrier();
    for (int stride = 512; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] = max(sdata[tid], sdata[tid + stride]);
        barrier();
    }
    max_value = sdata[0];
    float sum = 0.0;
    for (int i = tid; i < n; i += 1024) {
        float value = exp(logits[i] / temperature - max_value);
        probs[i] = value;
        sum += value;
    }
    sdata[tid] = sum;
    barrier();
    for (int stride = 512; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        barrier();
    }
    float inv_sum = 1.0 / sdata[0];
    for (int i = tid; i < n; i += 1024) probs[i] *= inv_sum;
}
)";

const char* glsl_multinomial = R"(
#version 450
layout(local_size_x = 1) in;
layout(set=0, binding=0) readonly buffer Probs { float probs[]; };
layout(set=0, binding=1) writeonly buffer OutToken { int out_token[]; };
layout(push_constant) uniform PC { int n; float coin; };
void main() {
    float cdf = 0.0;
    int selected = n - 1;
    for (int i = 0; i < n; ++i) {
        cdf += probs[i];
        if (coin < cdf) {
            selected = i;
            break;
        }
    }
    out_token[0] = selected;
}
)";

const char* glsl_argmax = R"(
#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) readonly buffer Logits { float logits[]; };
layout(set=0, binding=1) writeonly buffer OutToken { int out_token[]; };
layout(push_constant) uniform PC { int n; };
shared float s_value[256];
shared int s_index[256];

void main() {
    int tid = int(gl_LocalInvocationID.x);
    float best_value = -1.0 / 0.0;
    int best_index = 0;
    for (int i = tid; i < n; i += 256) {
        float value = logits[i];
        if (value > best_value) {
            best_value = value;
            best_index = i;
        }
    }
    s_value[tid] = best_value;
    s_index[tid] = best_index;
    barrier();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && s_value[tid + stride] > s_value[tid]) {
            s_value[tid] = s_value[tid + stride];
            s_index[tid] = s_index[tid + stride];
        }
        barrier();
    }
    if (tid == 0) out_token[0] = s_index[0];
}
)";

const char* glsl_embed_q4 = R"(
#version 450
layout(local_size_x = 256) in;
layout(set=0, binding=0) buffer OutBuf { float out_buf[]; };
layout(set=0, binding=1) buffer TableBuf { uint table[]; };
layout(push_constant) uniform PC { int token; int dim; int be; };
const float Q4_DEQUANT[16] = float[16](-8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);

uint get_byte(int idx) {
    return (table[idx >> 2] >> ((idx & 3) * 8)) & 0xFFu;
}

float fp16_to_fp32(uint lo, uint hi) {
    return unpackHalf2x16(lo | (hi << 8)).x;
}

void main() {
    int idx = int(gl_GlobalInvocationID.x);
    if (idx >= dim) return;
    int block_idx = idx / 32; int elem_in_block = idx % 32;
    int block_offset = token * ((dim / 32) * 18) + block_idx * 18;
    float scale;
    if (be == 1) {
        scale = fp16_to_fp32(get_byte(block_offset+1), get_byte(block_offset));
    } else {
        scale = fp16_to_fp32(get_byte(block_offset), get_byte(block_offset+1));
    }
    int byte_idx = elem_in_block < 16 ? elem_in_block : elem_in_block - 16;
    uint qb = get_byte(block_offset + 2 + byte_idx);
    int q = elem_in_block < 16 ? int(qb & 0xFu) : int(qb >> 4);
    out_buf[idx] = Q4_DEQUANT[q] * scale;
}
)";

// ----------------------------------------------------------------------------
// Qwen3.6 kernels. Static matrices are expanded once to FP16 in VRAM. Only the
// routed expert matrices remain quantized in the imported host-memory GGUF.

const char* glsl_matvec_f16 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer O { float o[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=2) readonly buffer W { uint w[]; };
layout(push_constant) uniform PC { int k; int n; int accum; int out_offset; };
float half_at(int i) { uint z=w[i>>1]; return unpackHalf2x16((i&1)==0?z:(z>>16)).x; }
void main(){
    int row=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID);
    if(row>=n)return;
    int lane=int(gl_SubgroupInvocationID); float v=0.0;
    int base=row*k;
    for(int c=lane;c<k;c+=int(gl_SubgroupSize)) v += half_at(base+c)*x[c];
    v=subgroupAdd(v);
    if(subgroupElect()) o[out_offset+row]=(accum!=0?o[out_offset+row]:0.0)+v;
})";

const char* glsl_matvec_f32 = R"(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer O { float o[]; };
layout(set=0,binding=1) readonly buffer X { float x[]; };
layout(set=0,binding=2) readonly buffer W { float w[]; };
layout(push_constant) uniform PC { int k; int n; int accum; int out_offset; };
void main(){
    int row=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID);
    if(row>=n)return;
    int lane=int(gl_SubgroupInvocationID); float v=0.0; int base=row*k;
    for(int c=lane;c<k;c+=int(gl_SubgroupSize)) v += w[base+c]*x[c];
    v=subgroupAdd(v);
    if(subgroupElect()) o[out_offset+row]=(accum!=0?o[out_offset+row]:0.0)+v;
})";

const char* glsl_embed_f16 = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float o[]; };
layout(set=0,binding=1) readonly buffer W { uint w[]; };
layout(push_constant) uniform PC { int token; int dim; int unused; };
float half_at(int i){uint z=w[i>>1];return unpackHalf2x16((i&1)==0?z:(z>>16)).x;}
void main(){int i=int(gl_GlobalInvocationID.x);if(i<dim)o[i]=half_at(token*dim+i);}
)";

const char* glsl_full_q_norm_rope = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer Q { float q[]; };
layout(set=0,binding=1) readonly buffer QF { float qf[]; };
layout(set=0,binding=2) readonly buffer N { float normw[]; };
layout(push_constant) uniform PC { int pos; int heads; int head_dim; int rot_dim; float theta; };
shared float s[256];
void main(){
 int h=int(gl_WorkGroupID.x),t=int(gl_LocalInvocationID.x); if(h>=heads)return;
 int src=h*head_dim*2; float v=t<head_dim?qf[src+t]:0.0; s[t]=v*v; barrier();
 for(int d=128;d>0;d>>=1){if(t<d)s[t]+=s[t+d];barrier();}
 float inv=inversesqrt(s[0]/float(head_dim)+1e-6); if(t<head_dim)q[h*head_dim+t]=v*inv*normw[t];
 memoryBarrierBuffer();barrier();
 if(t<rot_dim/2){int b=h*head_dim;float a=q[b+t],c=q[b+t+rot_dim/2];float f=float(pos)/pow(theta,float(t)/float(rot_dim/2));float co=cos(f),si=sin(f);q[b+t]=a*co-c*si;q[b+t+rot_dim/2]=a*si+c*co;}
})";

const char* glsl_full_k_norm_store = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer K { float k[]; };
layout(set=0,binding=1) readonly buffer N { float normw[]; };
layout(set=0,binding=2) buffer C { float cache[]; };
layout(push_constant) uniform PC { int pos; int seq; int slot; int heads; int head_dim; int rot_dim; float theta; };
shared float s[256];
void main(){
 int h=int(gl_WorkGroupID.x),t=int(gl_LocalInvocationID.x);if(h>=heads)return;
 float v=t<head_dim?k[h*head_dim+t]:0.0;s[t]=v*v;barrier();for(int d=128;d>0;d>>=1){if(t<d)s[t]+=s[t+d];barrier();}
 int base=(slot*seq+pos)*heads*head_dim+h*head_dim;float inv=inversesqrt(s[0]/float(head_dim)+1e-6);if(t<head_dim)cache[base+t]=v*inv*normw[t];
 memoryBarrierBuffer();barrier();if(t<rot_dim/2){float a=cache[base+t],b=cache[base+t+rot_dim/2];float f=float(pos)/pow(theta,float(t)/float(rot_dim/2));float co=cos(f),si=sin(f);cache[base+t]=a*co-b*si;cache[base+t+rot_dim/2]=a*si+b*co;}
})";

const char* glsl_full_v_store = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer V { float v[]; };
layout(set=0,binding=1) writeonly buffer C { float cache[]; };
layout(push_constant) uniform PC { int pos; int seq; int slot; int count; };
void main(){int i=int(gl_GlobalInvocationID.x);if(i<count)cache[(slot*seq+pos)*count+i]=v[i];}
)";

const char* glsl_full_attention_gated = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) buffer S { float score[]; };
layout(set=0,binding=2) readonly buffer Q { float q[]; };
layout(set=0,binding=3) readonly buffer QF { float qf[]; };
layout(set=0,binding=4) readonly buffer KC { float kc[]; };
layout(set=0,binding=5) readonly buffer VC { float vc[]; };
layout(push_constant) uniform PC { int pos; int seq; int slot; int kv_heads; int kv_mul; int head_dim; };
shared float red[256];
void main(){
 int h=int(gl_WorkGroupID.x),tid=int(gl_LocalInvocationID.x),kh=h/kv_mul;float scale=inversesqrt(float(head_dim));
 int cb=slot*seq*kv_heads*head_dim;
 for(int t=tid;t<=pos;t+=256){float z=0.0;int kb=cb+t*kv_heads*head_dim+kh*head_dim;for(int j=0;j<head_dim;j++)z+=q[h*head_dim+j]*kc[kb+j];score[h*seq+t]=z*scale;}
 barrier();float m=-3.402823e38;for(int t=tid;t<=pos;t+=256)m=max(m,score[h*seq+t]);red[tid]=m;barrier();for(int d=128;d>0;d>>=1){if(tid<d)red[tid]=max(red[tid],red[tid+d]);barrier();}m=red[0];
 float sm=0.0;for(int t=tid;t<=pos;t+=256){float e=exp(score[h*seq+t]-m);score[h*seq+t]=e;sm+=e;}red[tid]=sm;barrier();for(int d=128;d>0;d>>=1){if(tid<d)red[tid]+=red[tid+d];barrier();}float inv=1.0/red[0];
 if(tid<head_dim){float z=0.0;for(int t=0;t<=pos;t++)z+=score[h*seq+t]*inv*vc[cb+t*kv_heads*head_dim+kh*head_dim+tid];float gate=1.0/(1.0+exp(-qf[h*head_dim*2+head_dim+tid]));outv[h*head_dim+tid]=z*gate;}
})";

const char* glsl_gdn_conv = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer QKV { float qkv[]; };
layout(set=0,binding=1) buffer H { float hist[]; };
layout(set=0,binding=2) readonly buffer W { float cw[]; };
layout(push_constant) uniform PC { int slot; int channels; int unused0; int unused1; };
void main(){int c=int(gl_GlobalInvocationID.x);if(c>=channels)return;int b=slot*3*channels+c;float x=qkv[c];float z=hist[b]*cw[c*4]+hist[b+channels]*cw[c*4+1]+hist[b+2*channels]*cw[c*4+2]+x*cw[c*4+3];hist[b]=hist[b+channels];hist[b+channels]=hist[b+2*channels];hist[b+2*channels]=x;qkv[c]=z/(1.0+exp(-z));}
)";

const char* glsl_gdn_qk_norm = R"(
#version 450
layout(local_size_x=128) in;
layout(set=0,binding=0) buffer A { float qkv[]; };
layout(push_constant) uniform PC { int heads; int dim; int k_offset; int unused; };
shared float sq[128],sk[128];
void main(){int h=int(gl_WorkGroupID.x),i=int(gl_LocalInvocationID.x);if(h>=heads)return;float q=qkv[h*dim+i],k=qkv[k_offset+h*dim+i];sq[i]=q*q;sk[i]=k*k;barrier();for(int d=64;d>0;d>>=1){if(i<d){sq[i]+=sq[i+d];sk[i]+=sk[i+d];}barrier();}qkv[h*dim+i]=q*inversesqrt(sq[0]+1e-6);qkv[k_offset+h*dim+i]=k*inversesqrt(sk[0]+1e-6);}
)";

const char* glsl_gdn_params = R"(
#version 450
layout(local_size_x=32) in;
layout(set=0,binding=0) buffer A { float alpha[]; };
layout(set=0,binding=1) buffer B { float beta[]; };
layout(set=0,binding=2) readonly buffer SA { float av[]; };
layout(set=0,binding=3) readonly buffer DT { float dt[]; };
layout(push_constant) uniform PC { int count; int unused0; int unused1; int unused2; };
void main(){int i=int(gl_GlobalInvocationID.x);if(i<count){float z=alpha[i]+dt[i];float sp=max(z,0.0)+log(1.0+exp(-abs(z)));alpha[i]=exp(sp*av[i]);beta[i]=1.0/(1.0+exp(-beta[i]));}}
)";

const char* glsl_gdn_update = R"(
#version 450
layout(local_size_x=128) in;
layout(set=0,binding=0) writeonly buffer O { float core[]; };
layout(set=0,binding=1) readonly buffer QKV { float qkv[]; };
layout(set=0,binding=2) readonly buffer A { float decay[]; };
layout(set=0,binding=3) readonly buffer B { float beta[]; };
layout(set=0,binding=4) buffer ST { float state[]; };
layout(push_constant) uniform PC { int slot; int heads; int dim; int q_heads; };
// Qwen3.5/3.6 tiles the 16 Q/K heads across the 32 value heads as
// [qk0..qk15, qk0..qk15].  This differs from Qwen3-Next's adjacent-pair
// broadcast [qk0,qk0,qk1,qk1,...].
void main(){int h=int(gl_WorkGroupID.x),col=int(gl_LocalInvocationID.x);if(h>=heads)return;int qh=h%q_heads;int sb=(slot*heads+h)*dim*dim+col*dim;float d=decay[h],kv=0.0;for(int r=0;r<dim;r++)kv+=d*state[sb+r]*qkv[2048+qh*dim+r];float delta=(qkv[4096+h*dim+col]-kv)*beta[h];float z=0.0;for(int r=0;r<dim;r++){float s=d*state[sb+r]+qkv[2048+qh*dim+r]*delta;state[sb+r]=s;z+=s*qkv[qh*dim+r];}core[h*dim+col]=z*inversesqrt(float(dim));}
)";

const char* glsl_gdn_norm_gate = R"(
#version 450
layout(local_size_x=128) in;
layout(set=0,binding=0) writeonly buffer O { float outv[]; };
layout(set=0,binding=1) readonly buffer C { float core[]; };
layout(set=0,binding=2) readonly buffer Z { float gate[]; };
layout(set=0,binding=3) readonly buffer N { float normw[]; };
layout(push_constant) uniform PC { int heads; int dim; int unused0; int unused1; };
shared float s[128];
void main(){int h=int(gl_WorkGroupID.x),i=int(gl_LocalInvocationID.x);if(h>=heads)return;float v=core[h*dim+i];s[i]=v*v;barrier();for(int d=64;d>0;d>>=1){if(i<d)s[i]+=s[i+d];barrier();}float z=gate[h*dim+i],si=z/(1.0+exp(-z));outv[h*dim+i]=v*inversesqrt(s[0]/float(dim)+1e-6)*normw[i]*si;}
)";

const char* glsl_top8 = R"(
#version 450
layout(local_size_x=1) in;
layout(set=0,binding=0) readonly buffer L { float logits[]; };
layout(set=0,binding=1) writeonly buffer I { int ids[]; };
layout(set=0,binding=2) writeonly buffer W { float weights[]; };
layout(push_constant) uniform PC { int n; int top; int unused0; int unused1; };
void main(){float bv[8];int bi[8];for(int j=0;j<8;j++){bv[j]=-3.402823e38;bi[j]=0;}for(int i=0;i<n;i++){float v=logits[i];for(int j=0;j<top;j++)if(v>bv[j]){for(int k=top-1;k>j;k--){bv[k]=bv[k-1];bi[k]=bi[k-1];}bv[j]=v;bi[j]=i;break;}}float m=bv[0],s=0.0;for(int j=0;j<top;j++)s+=exp(bv[j]-m);for(int j=0;j<top;j++){ids[j]=bi[j];weights[j]=exp(bv[j]-m)/s;}}
)";

const char* glsl_silu_mul = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer G { float gate[]; };
layout(set=0,binding=1) readonly buffer U { float up[]; };
layout(push_constant) uniform PC { int n; int unused0; int unused1; int unused2; };
void main(){int i=int(gl_GlobalInvocationID.x);if(i<n){float v=gate[i];gate[i]=v/(1.0+exp(-v))*up[i];}}
)";

const char* glsl_finish_ffn = R"(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer X { float x[]; };
layout(set=0,binding=1) readonly buffer R { float routed[]; };
layout(set=0,binding=2) readonly buffer S { float shv[]; };
layout(set=0,binding=3) readonly buffer G { float sg[]; };
layout(push_constant) uniform PC { int n; int unused0; int unused1; int unused2; };
void main(){int i=int(gl_GlobalInvocationID.x);if(i<n)x[i]+=routed[i]+shv[i]/(1.0+exp(-sg[0]));}
)";

static std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open shader table file: " + path);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

const char* glsl_expert_helpers = R"(
layout(set=0,binding=2) readonly buffer W {uint wdata[];};
uint byte_word(const uint z,int i){return(z>>uint((i&3)*8))&255u;}
uint get_byte_w(int b){return byte_word(wdata[b>>2],b);}
uint get_u32_w(int b){int q=b>>2,s=(b&3)*8;uint a=wdata[q];return s==0?a:(a>>uint(s))|(wdata[q+1]<<uint(32-s));}
float half_w(int b){return unpackHalf2x16(get_byte_w(b)|(get_byte_w(b+1)<<8)).x;}
uint grid_byte(uvec2 g,int j){uint z=j<4?g.x:g.y;return(z>>uint((j&3)*8))&255u;}

// RADV handles the IQ tables efficiently when they are copied to LDS once per
// workgroup. Dynamic indexing of the large literal arrays directly was the
// dominant cost in the original port.
#if defined(EXPERT_IQ2XXS)
shared uvec2 iq_grid[256];
shared uint iq_signs[128];
void init_iq_tables(){
    for(uint i=gl_LocalInvocationIndex;i<256u;i+=256u)iq_grid[i]=iq2xxs_grid_const[i];
    for(uint i=gl_LocalInvocationIndex;i<128u;i+=256u)iq_signs[i]=IQ_SIGNS[i];
    barrier();
}
float iq2xxs_at(int base,int index){int bl=index>>8,i=index&255,g=i>>5,l=(i&31)>>3,j=i&7,bb=base+bl*66;uint a0=get_u32_w(bb+2+g*8),a1=get_u32_w(bb+6+g*8);float d=half_w(bb)*(0.5+float(a1>>28))*0.25;uint v=grid_byte(iq_grid[(a0>>uint(l*8))&255u],j);uint sign=iq_signs[(a1>>uint(l*7))&127u];return d*float(v)*((sign&(1u<<uint(j)))!=0u?-1.0:1.0);}
#elif defined(DOWN_IQ2S)
shared uvec2 iq_grid[1024];
void init_iq_tables(){
    for(uint i=gl_LocalInvocationIndex;i<1024u;i+=256u)iq_grid[i]=iq2s_grid_const[i];
    barrier();
}
float iq2s_at(int base,int index){int bl=index>>8,i=index&255,g=i>>5,l=(i&31)>>3,j=i&7,bb=base+bl*82;uint q=get_byte_w(bb+2+g*4+l),qh=get_byte_w(bb+66+g);uint gi=q|((qh<<uint(8-2*l))&0x300u);uint sc=get_byte_w(bb+74+g),sn=get_byte_w(bb+34+g*4+l);uint nib=(l<2)?(sc&15u):(sc>>4);float d=half_w(bb)*(0.5+float(nib))*0.25;uint v=grid_byte(iq_grid[gi],j);return d*float(v)*((sn&(1u<<uint(j)))!=0u?-1.0:1.0);}
#elif defined(DOWN_IQ3S)
shared uint iq_grid[512];
void init_iq_tables(){
    for(uint i=gl_LocalInvocationIndex;i<512u;i+=256u)iq_grid[i]=iq3s_grid_const[i];
    barrier();
}
float iq3s_at(int base,int index){int bl=index>>8,i=index&255,g=i>>5,l=(i&31)>>3,j=i&7,bb=base+bl*110,p=g>>1;uint qh=get_byte_w(bb+66+p*2+(g&1));int qb=bb+2+g*8;uint gi;if(j<4)gi=get_byte_w(qb+2*l)|((qh<<uint(8-2*l))&256u);else gi=get_byte_w(qb+2*l+1)|((qh<<uint(7-2*l))&256u);uint packed=iq_grid[gi],v=(packed>>uint((j&3)*8))&255u;uint sn=get_byte_w(bb+74+g*4+l),sc=get_byte_w(bb+106+p),nib=(g&1)==0?(sc&15u):(sc>>4);float d=half_w(bb)*float(1u+2u*nib);return d*float(v)*((sn&(1u<<uint(j)))!=0u?-1.0:1.0);}
#endif
)";

const char* glsl_expert_gate_up_body = R"(
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O {float outv[];};
layout(set=0,binding=1) readonly buffer X {float x[];};
layout(set=0,binding=3) readonly buffer IDS {int ids[];};
layout(push_constant) uniform PC {int base_byte;int rows;int cols;int top;};
void main(){init_iq_tables();int z=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID),slot=z/rows,row=z%rows,lane=int(gl_SubgroupInvocationID);if(slot>=top)return;int rb=base_byte+ids[slot]*rows*(cols/256)*66+row*(cols/256)*66;float s=0.0;for(int c=lane;c<cols;c+=int(gl_SubgroupSize))s+=iq2xxs_at(rb,c)*x[c];s=subgroupAdd(s);if(subgroupElect())outv[slot*rows+row]=s;}
)";

const char* glsl_expert_down_body = R"(
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O {float outv[];};
layout(set=0,binding=1) readonly buffer X {float hidden[];};
layout(set=0,binding=3) readonly buffer IDS {int ids[];};
layout(set=0,binding=4) readonly buffer RW {float route[];};
layout(push_constant) uniform PC {int base_byte;int rows;int cols;int top;};
void main(){init_iq_tables();int row=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID),lane=int(gl_SubgroupInvocationID);if(row>=rows)return;float total=0.0;for(int slot=0;slot<top;slot++){int rb;
#ifdef DOWN_IQ2S
rb=base_byte+ids[slot]*rows*(cols/256)*82+row*(cols/256)*82;
#else
rb=base_byte+ids[slot]*rows*(cols/256)*110+row*(cols/256)*110;
#endif
float s=0.0;for(int c=lane;c<cols;c+=int(gl_SubgroupSize)){
#ifdef DOWN_IQ2S
s+=iq2s_at(rb,c)*hidden[slot*cols+c];
#else
s+=iq3s_at(rb,c)*hidden[slot*cols+c];
#endif
}s=subgroupAdd(s);if(subgroupElect())total+=route[slot]*s;}if(subgroupElect())outv[row]=total;}
)";

static std::string build_expert_shader(const std::string& tables, const char* body, const char* define = nullptr) {
    std::string out = "#version 450\n";
    if (define) out += std::string("#define ") + define + " 1\n";
    out += tables;
    out += glsl_expert_helpers;
    out += body;
    return out;
}
// ----------------------------------------------------------------------------
// GGUF parsing

#if 0 // legacy dense-Qwen3 loader/forward retained only as a comparison reference

typedef struct { char name[128]; uint32_t n_dims; uint64_t dims[4]; uint32_t type; uint64_t offset; } TensorInfo;

static char* read_gguf_string(FILE* f) {
    uint64_t len;
    if (fread(&len, sizeof(uint64_t), 1, f) != 1) exit(EXIT_FAILURE);
    char* str = (char*)malloc(len + 1);
    if (fread(str, 1, len, f) != len) exit(EXIT_FAILURE);
    str[len] = '\0';
    return str;
}

static void skip_gguf_value(FILE* f, uint32_t type) {
    switch (type) {
        case 0:  { uint8_t v;  fread(&v, 1, 1, f); break; }
        case 1:  { int8_t v;   fread(&v, 1, 1, f); break; }
        case 2:  { uint16_t v; fread(&v, 2, 1, f); break; }
        case 3:  { int16_t v;  fread(&v, 2, 1, f); break; }
        case 4:  { uint32_t v; fread(&v, 4, 1, f); break; }
        case 5:  { int32_t v;  fread(&v, 4, 1, f); break; }
        case 6:  { float v;    fread(&v, 4, 1, f); break; }
        case 7:  { uint8_t v;  fread(&v, 1, 1, f); break; }
        case 8:  { char* s = read_gguf_string(f); free(s); break; }
        case 9: { uint32_t arr_type; uint64_t arr_len; fread(&arr_type, 4, 1, f); fread(&arr_len, 8, 1, f); for (uint64_t i = 0; i < arr_len; i++) skip_gguf_value(f, arr_type); break; }
        case 10: { uint64_t v; fread(&v, 8, 1, f); break; }
        case 11: { int64_t v;  fread(&v, 8, 1, f); break; }
        case 12: { double v;   fread(&v, 8, 1, f); break; }
        default: exit(EXIT_FAILURE);
    }
}

static uint64_t read_gguf_scalar(FILE* f, uint32_t type) {
    switch (type) {
        case 4:  { uint32_t v; fread(&v, 4, 1, f); return v; }
        case 5:  { int32_t v;  fread(&v, 4, 1, f); return (uint64_t)(int64_t)v; }
        case 10: { uint64_t v; fread(&v, 8, 1, f); return v; }
        case 11: { int64_t v;  fread(&v, 8, 1, f); return (uint64_t)v; }
        default: { skip_gguf_value(f, type); return 0; }
    }
}

static uint8_t* get_tensor_data(float* mapped, uint64_t data_offset, TensorInfo* tensors, int n_tensors, const char* name) {
    for (int i = 0; i < n_tensors; i++) {
        if (strcmp(tensors[i].name, name) == 0) return (uint8_t*)mapped + data_offset + tensors[i].offset;
    }
    fprintf(stderr, "Tensor not found: %s\n", name);
    exit(EXIT_FAILURE);
}

static int has_tensor(TensorInfo* tensors, int n_tensors, const char* name) {
    for (int i = 0; i < n_tensors; i++) { if (strcmp(tensors[i].name, name) == 0) return 1; }
    return 0;
}

static float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (h >> 15) & 0x1; uint32_t exp = (h >> 10) & 0x1F; uint32_t mant = h & 0x3FF; uint32_t f;
    if (exp == 0) {
        if (mant == 0) { f = sign << 31; }
        else { exp = 1; while ((mant & 0x400) == 0) { mant <<= 1; exp--; } mant &= 0x3FF; f = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13); }
    } else if (exp == 31) { f = (sign << 31) | 0x7F800000 | (mant << 13); }
    else { f = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13); }
    return *(float*)&f;
}

static void copy_f32_weights(float* dst, float* mapped, uint64_t data_offset, TensorInfo* tensors, int n_tensors, const char* name, int n_elements) {
    for (int i = 0; i < n_tensors; i++) {
        if (strcmp(tensors[i].name, name) == 0) {
            uint8_t* ptr = (uint8_t*)mapped + data_offset + tensors[i].offset;
            if (tensors[i].type == GGML_TYPE_F32) {
                memcpy(dst, ptr, n_elements * sizeof(float));
            } else if (tensors[i].type == GGML_TYPE_F16) {
                uint16_t* f16 = (uint16_t*)ptr;
                for (int j = 0; j < n_elements; j++) dst[j] = fp16_to_fp32(f16[j]);
            } else {
                fprintf(stderr, "Unsupported norm tensor type %u for %s\n", tensors[i].type, name);
                exit(EXIT_FAILURE);
            }
            return;
        }
    }
    fprintf(stderr, "Tensor not found: %s\n", name);
    exit(EXIT_FAILURE);
}

// ----------------------------------------------------------------------------
// Transformer model

typedef struct {
    int dim; int hidden_dim; int n_layers; int n_heads; int n_kv_heads;
    int vocab_size; int seq_len; int head_dim; int shared_classifier; float rope_freq_base;
} Config;

typedef struct {
    uint8_t* q_tokens; float* token_embedding_table; VulkanBuffer d_q_tokens;
    VulkanBuffer d_rms_att_weight;
    VulkanBuffer d_rms_ffn_weight;
    uint8_t** wq; uint8_t** wk; uint8_t** wv; uint8_t** wo; uint8_t** w1; uint8_t** w2; uint8_t** w3;
    VulkanBuffer d_wq[64]; VulkanBuffer d_wk[64]; VulkanBuffer d_wv[64]; VulkanBuffer d_wo[64];
    VulkanBuffer d_w1[64]; VulkanBuffer d_w2[64]; VulkanBuffer d_w3[64];
    VulkanBuffer d_q_norm_weights;
    VulkanBuffer d_k_norm_weights;
    VulkanBuffer d_rms_final_weight;
    uint8_t* wcls; VulkanBuffer d_wcls;
} TransformerWeights;

typedef struct {
    VulkanBuffer d_x; VulkanBuffer d_xb; VulkanBuffer d_hb; VulkanBuffer d_hb2;
    VulkanBuffer d_q; VulkanBuffer d_k; VulkanBuffer d_v; VulkanBuffer d_att;
    VulkanBuffer d_logits; VulkanBuffer d_probs; VulkanBuffer d_out_token;
    VulkanBuffer g_vals; VulkanBuffer g_idxs;
    VulkanBuffer d_key_cache; VulkanBuffer d_value_cache;
    float* logits; float* x;
} RunState;

typedef struct { Config config; TransformerWeights weights; RunState state; float* data; ssize_t file_size; } Transformer;

VulkanCompute::Pipeline pipe_rmsnorm, pipe_rmsnorm_multi, pipe_att, pipe_silu, pipe_accum, pipe_accum_rmsnorm, pipe_matmul, pipe_embed;
VulkanCompute::Pipeline pipe_softmax, pipe_argmax, pipe_multinomial;

static inline int divUp(int a, int b) { return (a + b - 1) / b; }

void malloc_run_state(RunState* s, Config* p) {
    int all_heads_dim = p->n_heads * p->head_dim;
    int kv_dim = p->n_kv_heads * p->head_dim;

    s->d_x = vk.create_device_buffer(p->dim * sizeof(float));
    s->d_xb = vk.create_device_buffer(std::max(p->dim, all_heads_dim) * sizeof(float));
    s->d_hb = vk.create_device_buffer(p->hidden_dim * sizeof(float));
    s->d_hb2 = vk.create_device_buffer(p->hidden_dim * sizeof(float));
    s->d_q = vk.create_device_buffer(all_heads_dim * sizeof(float));
    s->d_att = vk.create_device_buffer((size_t)p->n_heads * p->seq_len * sizeof(float));
    s->d_logits = vk.create_device_buffer((size_t)p->vocab_size * sizeof(float));
    s->d_probs = vk.create_device_buffer((size_t)p->vocab_size * sizeof(float));
    s->d_out_token = vk.create_host_buffer(sizeof(int));
    *(int*)s->d_out_token.mapped = 0;

    size_t kv_cache_size = (size_t)p->n_layers * p->seq_len * kv_dim * sizeof(float);
    s->d_key_cache = vk.create_device_buffer(kv_cache_size);
    s->d_value_cache = vk.create_device_buffer(kv_cache_size);
    vk.clear_buffer(s->d_key_cache);
    vk.clear_buffer(s->d_value_cache);

    s->logits = (float*)calloc(p->vocab_size, sizeof(float));
    s->x = (float*)calloc(p->dim, sizeof(float));
}

void free_run_state(RunState* s) {
    vk.destroy_buffer(s->d_x); vk.destroy_buffer(s->d_xb); vk.destroy_buffer(s->d_hb); vk.destroy_buffer(s->d_hb2);
    vk.destroy_buffer(s->d_q); vk.destroy_buffer(s->d_att); vk.destroy_buffer(s->d_logits); vk.destroy_buffer(s->d_probs);
    vk.destroy_buffer(s->d_out_token); vk.destroy_buffer(s->g_vals); vk.destroy_buffer(s->g_idxs);
    vk.destroy_buffer(s->d_key_cache); vk.destroy_buffer(s->d_value_cache);
    free(s->logits); free(s->x);
}

static size_t q4_0_bytes(int rows, int cols) { return (size_t)rows * (cols / 32) * 18; }

void memory_map_weights(TransformerWeights* w, Config* p, float* mapped, uint64_t data_offset, TensorInfo* tensors, int n_tensors) {
    char name[128];
    int all_heads_dim = p->n_heads * p->head_dim;
    int kv_dim = p->n_kv_heads * p->head_dim;
    if (p->n_layers > 64) throw std::runtime_error("This build supports at most 64 transformer layers");

    w->q_tokens = get_tensor_data(mapped, data_offset, tensors, n_tensors, "token_embd.weight");
    w->token_embedding_table = nullptr;
    size_t q_tokens_size = q4_0_bytes(p->vocab_size, p->dim);
    w->d_q_tokens = vk.create_device_buffer(q_tokens_size);
    vk.upload_buffer(w->d_q_tokens, w->q_tokens, q_tokens_size);

    std::vector<float> rms_att((size_t)p->n_layers * p->dim);
    std::vector<float> rms_ffn((size_t)p->n_layers * p->dim);
    std::vector<float> q_norm((size_t)p->n_layers * p->head_dim);
    std::vector<float> k_norm((size_t)p->n_layers * p->head_dim);
    std::vector<float> final_norm(p->dim);

    for (int l = 0; l < p->n_layers; l++) {
        sprintf(name, "blk.%d.attn_norm.weight", l);
        copy_f32_weights(rms_att.data() + (size_t)l * p->dim, mapped, data_offset, tensors, n_tensors, name, p->dim);
        sprintf(name, "blk.%d.ffn_norm.weight", l);
        copy_f32_weights(rms_ffn.data() + (size_t)l * p->dim, mapped, data_offset, tensors, n_tensors, name, p->dim);
        sprintf(name, "blk.%d.attn_q_norm.weight", l);
        copy_f32_weights(q_norm.data() + (size_t)l * p->head_dim, mapped, data_offset, tensors, n_tensors, name, p->head_dim);
        sprintf(name, "blk.%d.attn_k_norm.weight", l);
        copy_f32_weights(k_norm.data() + (size_t)l * p->head_dim, mapped, data_offset, tensors, n_tensors, name, p->head_dim);
    }

    copy_f32_weights(final_norm.data(), mapped, data_offset, tensors, n_tensors, "output_norm.weight", p->dim);

    w->d_rms_att_weight = vk.create_device_buffer(rms_att.size() * sizeof(float));
    w->d_rms_ffn_weight = vk.create_device_buffer(rms_ffn.size() * sizeof(float));
    w->d_q_norm_weights = vk.create_device_buffer(q_norm.size() * sizeof(float));
    w->d_k_norm_weights = vk.create_device_buffer(k_norm.size() * sizeof(float));
    w->d_rms_final_weight = vk.create_device_buffer(final_norm.size() * sizeof(float));
    vk.upload_buffer(w->d_rms_att_weight, rms_att.data(), rms_att.size() * sizeof(float));
    vk.upload_buffer(w->d_rms_ffn_weight, rms_ffn.data(), rms_ffn.size() * sizeof(float));
    vk.upload_buffer(w->d_q_norm_weights, q_norm.data(), q_norm.size() * sizeof(float));
    vk.upload_buffer(w->d_k_norm_weights, k_norm.data(), k_norm.size() * sizeof(float));
    vk.upload_buffer(w->d_rms_final_weight, final_norm.data(), final_norm.size() * sizeof(float));

    w->wq = (uint8_t**)malloc(p->n_layers * sizeof(uint8_t*));
    w->wk = (uint8_t**)malloc(p->n_layers * sizeof(uint8_t*));
    w->wv = (uint8_t**)malloc(p->n_layers * sizeof(uint8_t*));
    w->wo = (uint8_t**)malloc(p->n_layers * sizeof(uint8_t*));
    w->w1 = (uint8_t**)malloc(p->n_layers * sizeof(uint8_t*));
    w->w2 = (uint8_t**)malloc(p->n_layers * sizeof(uint8_t*));
    w->w3 = (uint8_t**)malloc(p->n_layers * sizeof(uint8_t*));

    for (int l = 0; l < p->n_layers; l++) {
        size_t wq_size = q4_0_bytes(p->dim, all_heads_dim);
        size_t wk_size = q4_0_bytes(p->dim, kv_dim);
        size_t wo_size = q4_0_bytes(all_heads_dim, p->dim);
        size_t w1_size = q4_0_bytes(p->dim, p->hidden_dim);
        size_t w2_size = q4_0_bytes(p->hidden_dim, p->dim);

        sprintf(name, "blk.%d.attn_q.weight", l); w->wq[l] = get_tensor_data(mapped, data_offset, tensors, n_tensors, name);
        w->d_wq[l] = vk.create_device_buffer(wq_size); vk.upload_buffer(w->d_wq[l], w->wq[l], wq_size);
        
        sprintf(name, "blk.%d.attn_k.weight", l); w->wk[l] = get_tensor_data(mapped, data_offset, tensors, n_tensors, name);
        w->d_wk[l] = vk.create_device_buffer(wk_size); vk.upload_buffer(w->d_wk[l], w->wk[l], wk_size);
        
        sprintf(name, "blk.%d.attn_v.weight", l); w->wv[l] = get_tensor_data(mapped, data_offset, tensors, n_tensors, name);
        w->d_wv[l] = vk.create_device_buffer(wk_size); vk.upload_buffer(w->d_wv[l], w->wv[l], wk_size);
        
        sprintf(name, "blk.%d.attn_output.weight", l); w->wo[l] = get_tensor_data(mapped, data_offset, tensors, n_tensors, name);
        w->d_wo[l] = vk.create_device_buffer(wo_size); vk.upload_buffer(w->d_wo[l], w->wo[l], wo_size);
        
        sprintf(name, "blk.%d.ffn_gate.weight", l); w->w1[l] = get_tensor_data(mapped, data_offset, tensors, n_tensors, name);
        w->d_w1[l] = vk.create_device_buffer(w1_size); vk.upload_buffer(w->d_w1[l], w->w1[l], w1_size);
        
        sprintf(name, "blk.%d.ffn_down.weight", l); w->w2[l] = get_tensor_data(mapped, data_offset, tensors, n_tensors, name);
        w->d_w2[l] = vk.create_device_buffer(w2_size); vk.upload_buffer(w->d_w2[l], w->w2[l], w2_size);
        
        sprintf(name, "blk.%d.ffn_up.weight", l); w->w3[l] = get_tensor_data(mapped, data_offset, tensors, n_tensors, name);
        w->d_w3[l] = vk.create_device_buffer(w1_size); vk.upload_buffer(w->d_w3[l], w->w3[l], w1_size);
    }

    if (p->shared_classifier) { w->wcls = w->q_tokens; w->d_wcls = w->d_q_tokens; }
    else {
        w->wcls = get_tensor_data(mapped, data_offset, tensors, n_tensors, "output.weight");
        size_t wcls_size = q4_0_bytes(p->vocab_size, p->dim);
        w->d_wcls = vk.create_device_buffer(wcls_size);
        vk.upload_buffer(w->d_wcls, w->wcls, wcls_size);
    }
}

void read_checkpoint(char* checkpoint, Config* config, TransformerWeights* weights, float** data, ssize_t* file_size, int ctx_length) {
    FILE* file = fopen(checkpoint, "rb");
    if (!file) { fprintf(stderr, "Couldn't open checkpoint %s\n", checkpoint); exit(EXIT_FAILURE); }

    fseeko(file, 0, SEEK_END); *file_size = ftello(file); fseeko(file, 0, SEEK_SET);

    uint32_t magic, version; uint64_t n_tensors, n_kv;
    fread(&magic, 4, 1, file);
    if (magic != GGUF_MAGIC) exit(EXIT_FAILURE);
    fread(&version, 4, 1, file); fread(&n_tensors, 8, 1, file); fread(&n_kv, 8, 1, file);

    uint32_t alignment = 32;
    config->head_dim = 0; config->n_kv_heads = 0; config->rope_freq_base = 1000000.0f;

    for (uint64_t i = 0; i < n_kv; i++) {
        char* key = read_gguf_string(file);
        uint32_t vtype; fread(&vtype, 4, 1, file);
        int handled = 0;
        if (vtype == 4 || vtype == 5 || vtype == 10 || vtype == 11) {
            uint64_t val = read_gguf_scalar(file, vtype); handled = 1;
            if (strcmp(key, "qwen3.embedding_length") == 0) config->dim = val;
            else if (strcmp(key, "qwen3.feed_forward_length") == 0) config->hidden_dim = val;
            else if (strcmp(key, "qwen3.block_count") == 0) config->n_layers = val;
            else if (strcmp(key, "qwen3.attention.head_count") == 0) config->n_heads = val;
            else if (strcmp(key, "qwen3.attention.head_count_kv") == 0) config->n_kv_heads = val;
            else if (strcmp(key, "qwen3.context_length") == 0) config->seq_len = val;
            else if (strcmp(key, "qwen3.attention.key_length") == 0) config->head_dim = val;
            else if (strcmp(key, "general.alignment") == 0) alignment = val;
        } else if (vtype == 6) {
            float val; fread(&val, 4, 1, file); handled = 1;
            if (strcmp(key, "qwen3.rope.freq_base") == 0) config->rope_freq_base = val;
        }
        if (!handled) skip_gguf_value(file, vtype);
        free(key);
    }

    TensorInfo* tensors = (TensorInfo*)calloc(n_tensors, sizeof(TensorInfo));
    for (uint64_t i = 0; i < n_tensors; i++) {
        char* tname = read_gguf_string(file);
        strncpy(tensors[i].name, tname, sizeof(tensors[i].name) - 1); free(tname);
        fread(&tensors[i].n_dims, 4, 1, file);
        for (uint32_t d = 0; d < tensors[i].n_dims; d++) fread(&tensors[i].dims[d], 8, 1, file);
        fread(&tensors[i].type, 4, 1, file); fread(&tensors[i].offset, 8, 1, file);
    }

    long hdr_end = ftello(file);
    uint64_t data_offset = ((uint64_t)(hdr_end + alignment - 1) / alignment) * alignment;
    
#if defined _WIN32
    HANDLE hMap = CreateFileMapping((HANDLE)_get_osfhandle(_fileno(file)), NULL, PAGE_READONLY, 0, 0, NULL);
    *data = (float*)MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, *file_size);
#else
    *data = (float*)mmap(NULL, *file_size, PROT_READ, MAP_PRIVATE, fileno(file), 0);
#endif
    if (*data == NULL || *data == MAP_FAILED) { fprintf(stderr, "mmap failed!\n"); exit(EXIT_FAILURE); }
    fclose(file);

    if (config->n_kv_heads == 0) config->n_kv_heads = config->n_heads;
    if (config->head_dim == 0) config->head_dim = config->dim / config->n_heads;
    config->vocab_size = 0;
    for (uint64_t i = 0; i < n_tensors; i++) {
        if (strcmp(tensors[i].name, "token_embd.weight") == 0) { config->vocab_size = tensors[i].dims[1]; break; }
    }
    config->shared_classifier = !has_tensor(tensors, n_tensors, "output.weight");
    if (ctx_length != 0 && ctx_length <= config->seq_len) config->seq_len = ctx_length;

    memory_map_weights(weights, config, *data, data_offset, tensors, n_tensors);
    free(tensors);

    printf("Loaded GGUF: dim=%d hidden=%d layers=%d heads=%d kv_heads=%d head_dim=%d vocab=%d seq=%d tied=%d\n",
           config->dim, config->hidden_dim, config->n_layers, config->n_heads, config->n_kv_heads,
           config->head_dim, config->vocab_size, config->seq_len, config->shared_classifier);
}

void build_transformer(Transformer* t, char* checkpoint_path, int ctx_length) {
    read_checkpoint(checkpoint_path, &t->config, &t->weights, &t->data, &t->file_size, ctx_length);
    malloc_run_state(&t->state, &t->config);
}

void free_transformer(Transformer* t) {
    free(t->weights.token_embedding_table);
    vk.destroy_buffer(t->weights.d_q_tokens); 
    vk.destroy_buffer(t->weights.d_rms_att_weight); vk.destroy_buffer(t->weights.d_rms_ffn_weight);
    vk.destroy_buffer(t->weights.d_q_norm_weights); vk.destroy_buffer(t->weights.d_k_norm_weights); vk.destroy_buffer(t->weights.d_rms_final_weight);
    free(t->weights.wq); free(t->weights.wk); free(t->weights.wv); free(t->weights.wo);
    free(t->weights.w1); free(t->weights.w2); free(t->weights.w3);
    for (int l = 0; l < t->config.n_layers; l++) {
        vk.destroy_buffer(t->weights.d_wq[l]); vk.destroy_buffer(t->weights.d_wk[l]); vk.destroy_buffer(t->weights.d_wv[l]);
        vk.destroy_buffer(t->weights.d_wo[l]); vk.destroy_buffer(t->weights.d_w1[l]); vk.destroy_buffer(t->weights.d_w2[l]); vk.destroy_buffer(t->weights.d_w3[l]);
    }
    if (!t->config.shared_classifier) vk.destroy_buffer(t->weights.d_wcls);
#if defined _WIN32
    UnmapViewOfFile(t->data);
#else
    if (t->data != MAP_FAILED) munmap(t->data, t->file_size);
#endif
    free_run_state(&t->state);
}

void reset_transformer_kv(Transformer* t) {
    vk.clear_buffer(t->state.d_key_cache);
    vk.clear_buffer(t->state.d_value_cache);
}

// ----------------------------------------------------------------------------
// Push Constant Structs

struct PC_Embed { int token; int dim; int be; };
struct PC_RMSNorm { int size; int elementsPerThread; int weight_offset; int in_offset; int out_offset; };
struct PC_MatMul { int k; int n; int accum; int out_offset; };
struct PC_RMSNormMulti {
    int head_dim; int elementsPerThread; int n_heads; int weight_offset;
    int in_offset; int out_offset; int pos; float theta_base;
};
struct PC_Att { int pos; int seq_len; int kv_dim; int kv_mul; int head_size; int loff; };
struct PC_Accum { int size; };
struct PC_AccumRMSNorm { int size; int elementsPerThread; int weight_offset; };
struct PC_SiLU { int hidden_dim; };
struct PC_Argmax { int n; };
struct PC_Softmax { int n; float temperature; };
struct PC_Multinomial { int n; float coin; };
// ----------------------------------------------------------------------------
// Target forward

float* forward(Transformer* transformer, int token, int pos,
               bool need_logits = true, bool greedy = true) {
    Config* p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;
    int kv_dim = p->n_kv_heads * p->head_dim;
    int kv_mul = p->n_heads / p->n_kv_heads;
    int all_heads_dim = p->n_heads * p->head_dim;
    if (pos < 0 || pos >= p->seq_len) throw std::runtime_error("forward position exceeds context length");

    vk.begin_commands();

    PC_Embed pc_embed = {token, p->dim, 0};
    vk.dispatch(pipe_embed, {&s->d_x, &w->d_q_tokens}, &pc_embed, sizeof(pc_embed), divUp(p->dim, 256), 1, 1);
    vk.compute_barrier({&s->d_x});

    for (int l = 0; l < p->n_layers; l++) {
        uint64_t loff = l * (uint64_t)p->seq_len * kv_dim;
        int kv_offset = (int)(loff + (uint64_t)pos * kv_dim);

        // Later layers receive their normalized input from the fused residual +
        // RMSNorm dispatch at the end of the preceding layer.
        if (l == 0) {
            PC_RMSNorm pc_rms = {p->dim, divUp(p->dim, 1024), 0, 0, 0};
            vk.dispatch(pipe_rmsnorm, {&s->d_xb, &s->d_x, &w->d_rms_att_weight}, &pc_rms, sizeof(pc_rms), 1, 1, 1);
            vk.compute_barrier({&s->d_xb});
        }

        // Q/K/V are independent branches reading the same normalized input.
        PC_MatMul pc_mm_q = {p->dim, all_heads_dim, 0, 0};
        vk.dispatch(pipe_matmul, {&s->d_q, &s->d_xb, &w->d_wq[l]}, &pc_mm_q, sizeof(pc_mm_q), vk.matmul_groups(all_heads_dim), 1, 1);

        PC_MatMul pc_mm_k = {p->dim, kv_dim, 0, kv_offset};
        vk.dispatch(pipe_matmul, {&s->d_key_cache, &s->d_xb, &w->d_wk[l]}, &pc_mm_k, sizeof(pc_mm_k), vk.matmul_groups(kv_dim), 1, 1);

        PC_MatMul pc_mm_v = {p->dim, kv_dim, 0, kv_offset};
        vk.dispatch(pipe_matmul, {&s->d_value_cache, &s->d_xb, &w->d_wv[l]}, &pc_mm_v, sizeof(pc_mm_v), vk.matmul_groups(kv_dim), 1, 1);
        vk.compute_barrier({&s->d_q, &s->d_key_cache, &s->d_value_cache});

        // Fuse per-head RMSNorm and RoPE. Q and K remain independent branches.
        PC_RMSNormMulti pc_rms_q = {
            p->head_dim, divUp(p->head_dim, 128), p->n_heads,
            l * p->head_dim, 0, 0, pos, p->rope_freq_base
        };
        vk.dispatch(pipe_rmsnorm_multi, {&s->d_q, &s->d_q, &w->d_q_norm_weights}, &pc_rms_q, sizeof(pc_rms_q), p->n_heads, 1, 1);

        PC_RMSNormMulti pc_rms_k = {
            p->head_dim, divUp(p->head_dim, 128), p->n_kv_heads,
            l * p->head_dim, kv_offset, kv_offset, pos, p->rope_freq_base
        };
        vk.dispatch(pipe_rmsnorm_multi, {&s->d_key_cache, &s->d_key_cache, &w->d_k_norm_weights}, &pc_rms_k, sizeof(pc_rms_k), p->n_kv_heads, 1, 1);
        vk.compute_barrier({&s->d_q, &s->d_key_cache});

        PC_Att pc_att = {pos, p->seq_len, kv_dim, kv_mul, p->head_dim, (int)loff};
        vk.dispatch(pipe_att, {&s->d_q, &s->d_att, &s->d_q, &s->d_key_cache, &s->d_value_cache}, &pc_att, sizeof(pc_att), p->n_heads, 1, 1);
        vk.compute_barrier({&s->d_q});

        PC_MatMul pc_mm_wo = {all_heads_dim, p->dim, 0, 0};
        vk.dispatch(pipe_matmul, {&s->d_xb, &s->d_q, &w->d_wo[l]}, &pc_mm_wo, sizeof(pc_mm_wo), vk.matmul_groups(p->dim), 1, 1);
        vk.compute_barrier({&s->d_xb});

        // Fuse the attention residual add with the FFN RMSNorm.
        PC_AccumRMSNorm pc_acc_ffn = {p->dim, divUp(p->dim, 1024), l * p->dim};
        vk.dispatch(pipe_accum_rmsnorm, {&s->d_x, &s->d_xb, &w->d_rms_ffn_weight},
                    &pc_acc_ffn, sizeof(pc_acc_ffn), 1, 1, 1);
        vk.compute_barrier({&s->d_x, &s->d_xb});

        // Gate and up projections are independent branches.
        PC_MatMul pc_mm_w1 = {p->dim, p->hidden_dim, 0, 0};
        vk.dispatch(pipe_matmul, {&s->d_hb, &s->d_xb, &w->d_w1[l]}, &pc_mm_w1, sizeof(pc_mm_w1), vk.matmul_groups(p->hidden_dim), 1, 1);

        PC_MatMul pc_mm_w3 = {p->dim, p->hidden_dim, 0, 0};
        vk.dispatch(pipe_matmul, {&s->d_hb2, &s->d_xb, &w->d_w3[l]}, &pc_mm_w3, sizeof(pc_mm_w3), vk.matmul_groups(p->hidden_dim), 1, 1);
        vk.compute_barrier({&s->d_hb, &s->d_hb2});

        PC_SiLU pc_silu = {p->hidden_dim};
        vk.dispatch(pipe_silu, {&s->d_hb, &s->d_hb2}, &pc_silu, sizeof(pc_silu), divUp(p->hidden_dim, 256), 1, 1);
        vk.compute_barrier({&s->d_hb2});

        PC_MatMul pc_mm_w2 = {p->hidden_dim, p->dim, 0, 0};
        vk.dispatch(pipe_matmul, {&s->d_xb, &s->d_hb2, &w->d_w2[l]}, &pc_mm_w2, sizeof(pc_mm_w2), vk.matmul_groups(p->dim), 1, 1);
        vk.compute_barrier({&s->d_xb});

        // Prepare the next layer's attention input in-place. On the last layer,
        // prepare the classifier input only when logits are requested.
        if (l + 1 < p->n_layers) {
            PC_AccumRMSNorm pc_acc_next = {p->dim, divUp(p->dim, 1024), (l + 1) * p->dim};
            vk.dispatch(pipe_accum_rmsnorm, {&s->d_x, &s->d_xb, &w->d_rms_att_weight},
                        &pc_acc_next, sizeof(pc_acc_next), 1, 1, 1);
            vk.compute_barrier({&s->d_x, &s->d_xb});
        } else if (need_logits) {
            PC_AccumRMSNorm pc_acc_final = {p->dim, divUp(p->dim, 1024), 0};
            vk.dispatch(pipe_accum_rmsnorm, {&s->d_x, &s->d_xb, &w->d_rms_final_weight},
                        &pc_acc_final, sizeof(pc_acc_final), 1, 1, 1);
            vk.compute_barrier({&s->d_x, &s->d_xb});
        } else {
            PC_Accum pc_acc = {p->dim};
            vk.dispatch(pipe_accum, {&s->d_x, &s->d_xb}, &pc_acc, sizeof(pc_acc), divUp(p->dim, 256), 1, 1);
        }
    }

    if (need_logits) {
        PC_MatMul pc_mm_cls = {p->dim, p->vocab_size, 0, 0};
        vk.dispatch(pipe_matmul, {&s->d_logits, &s->d_xb, &w->d_wcls}, &pc_mm_cls, sizeof(pc_mm_cls), vk.matmul_groups(p->vocab_size), 1, 1);
        vk.compute_barrier({&s->d_logits});

        if (greedy) {
            PC_Argmax pc_argmax = {p->vocab_size};
            vk.dispatch(pipe_argmax, {&s->d_logits, &s->d_out_token}, &pc_argmax, sizeof(pc_argmax), 1, 1, 1);
            vk.compute_to_host_barrier(s->d_out_token);
        }
    }

    vk.end_commands();
    vk.submit_and_wait();

    // Greedy decoding reads d_out_token directly. Logits are downloaded only
    // when stochastic CPU sampling is requested.
    return s->logits;
}

// ----------------------------------------------------------------------------
#endif

// ----------------------------------------------------------------------------
// Qwen3.6 GGUF loader, device-resident static weights, and host-streamed MoE

struct TensorInfo36 {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {};
    uint32_t type = 0;
    uint64_t offset = 0;
};

static char* gguf_string36(FILE* f) {
    uint64_t n = 0;
    if (fread(&n, 8, 1, f) != 1 || n > (1ull << 32)) throw std::runtime_error("bad GGUF string");
    char* s = (char*)malloc((size_t)n + 1);
    if (!s || fread(s, 1, (size_t)n, f) != n) throw std::runtime_error("truncated GGUF string");
    s[n] = 0; return s;
}

static void skip_value36(FILE* f, uint32_t type) {
    static const int scalar_size[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    if (type == 8) { char* s=gguf_string36(f); free(s); return; }
    if (type == 9) { uint32_t t; uint64_t n; fread(&t,4,1,f);fread(&n,8,1,f);for(uint64_t i=0;i<n;i++)skip_value36(f,t);return; }
    if (type >= 13 || scalar_size[type] == 0) throw std::runtime_error("unsupported GGUF metadata type");
    fseeko(f, scalar_size[type], SEEK_CUR);
}

static uint64_t scalar_u64_36(FILE* f, uint32_t type) {
    if(type==4){uint32_t v;fread(&v,4,1,f);return v;} if(type==5){int32_t v;fread(&v,4,1,f);return (uint64_t)(int64_t)v;}
    if(type==10){uint64_t v;fread(&v,8,1,f);return v;} if(type==11){int64_t v;fread(&v,8,1,f);return (uint64_t)v;}
    skip_value36(f,type);return 0;
}

static std::vector<std::string> string_array36(FILE* f, uint32_t type) {
    if (type != 9) throw std::runtime_error("tokenizer metadata is not an array");
    uint32_t subtype; uint64_t n; fread(&subtype,4,1,f);fread(&n,8,1,f);
    if (subtype != 8 || n > 1000000) throw std::runtime_error("invalid GGUF string array");
    std::vector<std::string> out; out.reserve((size_t)n);
    for(uint64_t i=0;i<n;i++){char* s=gguf_string36(f);out.emplace_back(s);free(s);} return out;
}

static size_t ggml_block_size36(uint32_t type) {
    switch(type){case GGML_TYPE_F32:return 4;case GGML_TYPE_F16:return 2;case GGML_TYPE_Q4_K:return Q4_K_BLOCK_SIZE;
    case GGML_TYPE_Q5_K:return Q5_K_BLOCK_SIZE;case GGML_TYPE_Q6_K:return Q6_K_BLOCK_SIZE;case GGML_TYPE_IQ2_XXS:return IQ2_XXS_BLOCK_SIZE;
    case GGML_TYPE_IQ2_S:return IQ2_S_BLOCK_SIZE;case GGML_TYPE_IQ3_S:return IQ3_S_BLOCK_SIZE;default:throw std::runtime_error("unsupported GGML tensor type "+std::to_string(type));}
}
static size_t ggml_block_elems36(uint32_t type){return type==GGML_TYPE_F32||type==GGML_TYPE_F16?1:QK_K;}
static uint64_t tensor_elements36(const TensorInfo36& t){uint64_t n=1;for(uint32_t i=0;i<t.n_dims;i++)n*=t.dims[i];return n;}
static size_t tensor_bytes36(const TensorInfo36& t){return (size_t)(tensor_elements36(t)/ggml_block_elems36(t.type))*ggml_block_size36(t.type);}

static float f16_f32_36(uint16_t h) {
    uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023,u;
    if(e==0){if(m==0)u=s<<31;else{int ee=-14;while((m&1024)==0){m<<=1;--ee;}m&=1023;u=(s<<31)|((uint32_t)(ee+127)<<23)|(m<<13);}}
    else if(e==31)u=(s<<31)|0x7f800000|(m<<13);else u=(s<<31)|((e+112)<<23)|(m<<13);
    float v;memcpy(&v,&u,4);return v;
}
static uint16_t f32_f16_36(float f) {
    uint32_t x;memcpy(&x,&f,4);uint32_t s=(x>>16)&0x8000,m=x&0x7fffff;int e=int((x>>23)&255)-127+15;
    if(e<=0){if(e<-10)return (uint16_t)s;m=(m|0x800000)>>(1-e);return (uint16_t)(s+((m+0x1000)>>13));}
    if(e>=31)return (uint16_t)(s|0x7c00);
    return (uint16_t)(s|(uint32_t(e)<<10)|((m+0x1000)>>13));
}
static uint16_t rd16(const uint8_t* p){uint16_t v;memcpy(&v,p,2);return v;}
static void scale_min_k4_36(int j,const uint8_t* q,uint8_t& d,uint8_t& m){if(j<4){d=q[j]&63;m=q[j+4]&63;}else{d=(q[j+4]&15)|((q[j-4]>>6)<<4);m=(q[j+4]>>4)|((q[j]>>6)<<4);}}

static void dequant_block36(uint32_t type,const uint8_t* p,float* y) {
    if(type==GGML_TYPE_Q4_K||type==GGML_TYPE_Q5_K){
        float d=f16_f32_36(rd16(p)),dm=f16_f32_36(rd16(p+2));const uint8_t* sc=p+4;const uint8_t* qh=type==GGML_TYPE_Q5_K?p+16:nullptr;const uint8_t* q=p+(type==GGML_TYPE_Q5_K?48:16);int is=0;uint8_t u1=1,u2=2;
        for(int g=0;g<4;g++){uint8_t s1,m1,s2,m2;scale_min_k4_36(is++,sc,s1,m1);scale_min_k4_36(is++,sc,s2,m2);for(int l=0;l<32;l++){int a=q[l]&15,b=q[l]>>4;if(qh){if(qh[l]&u1)a+=16;if(qh[l]&u2)b+=16;}y[g*64+l]=d*s1*a-dm*m1;y[g*64+32+l]=d*s2*b-dm*m2;}q+=32;u1<<=2;u2<<=2;}return;
    }
    if(type==GGML_TYPE_Q6_K){const uint8_t* ql=p;const uint8_t* qh=p+128;const int8_t* sc=(const int8_t*)(p+192);float d=f16_f32_36(rd16(p+208));for(int n=0;n<2;n++)for(int l=0;l<32;l++){int b=n*128;int i=l/16;y[b+l]=d*sc[n*8+i]*(((ql[n*64+l]&15)|(((qh[n*32+l]>>0)&3)<<4))-32);y[b+32+l]=d*sc[n*8+i+2]*(((ql[n*64+l+32]&15)|(((qh[n*32+l]>>2)&3)<<4))-32);y[b+64+l]=d*sc[n*8+i+4]*(((ql[n*64+l]>>4)|(((qh[n*32+l]>>4)&3)<<4))-32);y[b+96+l]=d*sc[n*8+i+6]*(((ql[n*64+l+32]>>4)|(((qh[n*32+l]>>6)&3)<<4))-32);}return;}
    throw std::runtime_error("static tensor uses unsupported dequant type");
}

struct Config36 {
    int dim=0,layers=0,heads=0,kv_heads=0,head_dim=0,rot_dim=0,vocab=0,seq=0;
    int vocab_size=0,seq_len=0;
    int experts=0,experts_used=0,expert_ff=0,shared_ff=0,full_interval=0;
    int conv_kernel=0,ssm_state=0,ssm_groups=0,ssm_vheads=0,ssm_inner=0;
    float rope_base=10000000.0f;
};
struct DeviceTensor36 { VulkanBuffer b; int k=0,n=0; };
struct ExpertView36 {
    VulkanBuffer b;
    const uint8_t* host=nullptr;
    size_t bytes=0,slice_bytes=0;
    uint32_t type=0;
    int base_byte=0,rows=0,cols=0;
};
struct Layer36 {
    bool recurrent=false; int attn_slot=-1,recur_slot=-1;
    VulkanBuffer expert_file; uint64_t expert_file_base=0;
    void* expert_host_allocation=nullptr; size_t expert_host_allocation_size=0;
    VulkanBuffer attn_norm,post_norm,q_norm,k_norm;
    DeviceTensor36 q,k,v,o,qkv,attn_gate,ssm_out,alpha,beta,router,sh_gate,sh_up,sh_down,sh_select;
    VulkanBuffer conv,dt,a,ssm_norm;
    ExpertView36 exp_gate,exp_up,exp_down;
};
struct Weights36 { DeviceTensor36 token,output;VulkanBuffer output_norm;std::vector<Layer36> layer; };
struct State36 {
    VulkanBuffer x,xb,tmp2048,qfull,q,k,v,attn,score,qkv,z,alpha,beta,core,gdn_out;
    VulkanBuffer router_logits,route_ids,route_weights,expert_gate,expert_up,routed,shared_gate,shared_up,shared_out,shared_scalar;
    VulkanBuffer logits,probs,out_token,key_cache,value_cache,conv_state,delta_state;
    VulkanBuffer expert_gate_stage,expert_up_stage,expert_down_stage;
    VulkanBuffer expert_gate_cache,expert_up_cache,expert_down_cache;
};
struct Transformer36 {
    Config36 config;Weights36 weights;State36 state;
    uint8_t* mapping=nullptr;size_t mapping_size=0;uint64_t data_offset=0;
    bool direct_expert_map=false;
    size_t gate_cache_bytes=0,up_cache_bytes=0,down_cache_bytes=0;
    std::unordered_map<std::string,TensorInfo36> tensors;
};

VulkanCompute::Pipeline p36_rms,p36_accum_norm,p36_mv16,p36_mv32,p36_embed,p36_qnorm,p36_knorm,p36_vstore,p36_attn;
VulkanCompute::Pipeline p36_conv,p36_qknorm,p36_params,p36_delta,p36_gnorm,p36_top8,p36_silu,p36_finish,p36_exp_gu,p36_down2,p36_down3;
VulkanCompute::Pipeline pipe_softmax,pipe_argmax,pipe_multinomial;

struct PCMat36{int k,n,accum,out_offset;};struct PCRms36{int size,ept,woff,ioff,ooff;};
struct PC4{int a,b,c,d;};struct PCQ36{int pos,heads,hd,rd;float theta;};struct PCK36{int pos,seq,slot,heads,hd,rd;float theta;};
struct PCA36{int pos,seq,slot,kvh,mul,hd;};

static uint32_t mat_groups36(int n){uint32_t sg=vk.forceSubgroup32?32:vk.subgroupProperties.subgroupSize;return (n+(256/(int)sg)-1)/(256/(int)sg);}
static const TensorInfo36& tensor36(const Transformer36& t,const std::string& name){auto it=t.tensors.find(name);if(it==t.tensors.end())throw std::runtime_error("missing tensor: "+name);return it->second;}
static const uint8_t* tensor_ptr36(const Transformer36& t,const TensorInfo36& ti){return t.mapping+t.data_offset+ti.offset;}

static VulkanBuffer upload_f32_36(const Transformer36& t,const std::string& name) {
    const auto& ti=tensor36(t,name);if(ti.type!=GGML_TYPE_F32)throw std::runtime_error(name+" must be F32");size_t bytes=tensor_bytes36(ti);VulkanBuffer b=vk.create_device_buffer(bytes);vk.upload_buffer(b,tensor_ptr36(t,ti),bytes);return b;
}
static size_t upload_chunk_bytes36() {
    static const size_t bytes=[](){
        long mb=64;
        if(const char* env=getenv("QWEN36_UPLOAD_CHUNK_MB")){
            char* end=nullptr;long parsed=strtol(env,&end,10);
            if(!end||*end!='\0'||parsed<4||parsed>256)throw std::runtime_error("QWEN36_UPLOAD_CHUNK_MB must be between 4 and 256");
            mb=parsed;
        }
        return (size_t)mb*1024*1024;
    }();
    return bytes;
}
static DeviceTensor36 upload_matrix36(const Transformer36& t,const std::string& name,bool keep_f32=false) {
    const auto& ti=tensor36(t,name);if(ti.n_dims<1)throw std::runtime_error(name+" is empty");DeviceTensor36 out;out.k=(int)ti.dims[0];out.n=ti.n_dims>1?(int)ti.dims[1]:1;uint64_t nel=tensor_elements36(ti);
    if(keep_f32){if(ti.type!=GGML_TYPE_F32)throw std::runtime_error(name+" expected F32");out.b=vk.create_device_buffer(nel*4);vk.upload_buffer(out.b,tensor_ptr36(t,ti),nel*4);return out;}
    if(nel%2!=0)throw std::runtime_error(name+" FP16 upload size is not four-byte aligned");
    const bool quantized=ti.type!=GGML_TYPE_F16&&ti.type!=GGML_TYPE_F32;
    if(quantized&&nel%QK_K!=0)throw std::runtime_error(name+" quantized element count is not block aligned");
    size_t chunk_elems=(upload_chunk_bytes36()/sizeof(uint16_t)/QK_K)*QK_K;
    if(chunk_elems==0)chunk_elems=QK_K;
    chunk_elems=(size_t)std::min<uint64_t>(nel,chunk_elems);
    // Matrix dimensions in this model are block aligned. Keep all copy sizes a
    // multiple of four as required by vkCmdCopyBuffer.
    if(chunk_elems%2)chunk_elems++;
    out.b=vk.create_device_buffer(nel*sizeof(uint16_t));
    VulkanBuffer staging=vk.create_host_buffer(chunk_elems*sizeof(uint16_t));
    const uint8_t* src=tensor_ptr36(t,ti);
    try{
        for(uint64_t first=0;first<nel;first+=chunk_elems){
            size_t count=(size_t)std::min<uint64_t>(chunk_elems,nel-first);
            uint16_t* dst=static_cast<uint16_t*>(staging.mapped);
            if(ti.type==GGML_TYPE_F16){
                memcpy(dst,src+first*sizeof(uint16_t),count*sizeof(uint16_t));
            }else if(ti.type==GGML_TYPE_F32){
                const float* f=reinterpret_cast<const float*>(src)+first;
                for(size_t i=0;i<count;i++)dst[i]=f32_f16_36(f[i]);
            }else{
                if(first%QK_K||count%QK_K)throw std::runtime_error(name+" upload chunk is not quantization-block aligned");
                const size_t bs=ggml_block_size36(ti.type),first_block=(size_t)(first/QK_K),blocks=count/QK_K;
                float temp[QK_K];
                for(size_t b=0;b<blocks;b++){
                    dequant_block36(ti.type,src+(first_block+b)*bs,temp);
                    for(int j=0;j<QK_K;j++)dst[b*QK_K+j]=f32_f16_36(temp[j]);
                }
            }
            vk.upload_staging_buffer(out.b,staging,count*sizeof(uint16_t),first*sizeof(uint16_t));
        }
    }catch(...){vk.destroy_buffer(staging);vk.destroy_buffer(out.b);throw;}
    vk.destroy_buffer(staging);return out;
}
static ExpertView36 expert_view36(const Transformer36& t,const std::string& name,const Layer36& layer) {
    const auto& ti=tensor36(t,name);ExpertView36 v;v.type=ti.type;v.cols=(int)ti.dims[0];v.rows=(int)ti.dims[1];
    v.host=tensor_ptr36(t,ti);v.bytes=tensor_bytes36(ti);v.slice_bytes=v.bytes/(size_t)t.config.experts;
    if(v.slice_bytes*(size_t)t.config.experts!=v.bytes)throw std::runtime_error(name+" cannot be split by expert");
    if(t.direct_expert_map){uint64_t absolute=t.data_offset+ti.offset;uint64_t relative=absolute-layer.expert_file_base;v.b=vk.descriptor_view(layer.expert_file,relative,v.bytes);v.base_byte=(int)(relative-v.b.descriptorOffset);}
    return v;
}
static void destroy_dt36(DeviceTensor36& t){vk.destroy_buffer(t.b);} 

static bool import_expert_layers36(Transformer36& t) {
    if(!vk.externalHostSupported){fprintf(stderr,"VK_EXT_external_memory_host is unavailable; using staged expert streaming.\n");return false;}
    // RADV buffer requirements are commonly 64 KiB even when the extension only
    // advertises 4 KiB host-pointer alignment. Two MiB windows cover both without
    // needing to remap or touch the GGUF padding.
    const uint64_t alignment=std::max<uint64_t>(vk.externalHostProperties.minImportedHostPointerAlignment,2ull*1024*1024);
    const uintptr_t mapping_begin=reinterpret_cast<uintptr_t>(t.mapping);
    const uintptr_t mapping_end=mapping_begin+t.mapping_size;

    auto release_imports=[&](){
        for(auto& layer:t.weights.layer){
            vk.destroy_buffer(layer.expert_file);
            if(layer.expert_host_allocation)free(layer.expert_host_allocation);
            layer.expert_host_allocation=nullptr;layer.expert_host_allocation_size=0;layer.expert_file_base=0;
        }
    };

    auto attempt=[&](bool anonymous,size_t& imported){
        imported=0;
        for(int l=0;l<t.config.layers;l++){
            std::string b="blk."+std::to_string(l)+".";
            const TensorInfo36* infos[3]={&tensor36(t,b+"ffn_down_exps.weight"),&tensor36(t,b+"ffn_gate_exps.weight"),&tensor36(t,b+"ffn_up_exps.weight")};
            uintptr_t first=UINTPTR_MAX,last=0;
            for(const TensorInfo36* ti:infos){uintptr_t begin=mapping_begin+t.data_offset+ti->offset;uintptr_t end=begin+tensor_bytes36(*ti);first=std::min(first,begin);last=std::max(last,end);}
            uintptr_t aligned_first=first-first%alignment;
            uintptr_t aligned_last=((last+alignment-1)/alignment)*alignment;
            if(aligned_first<mapping_begin||aligned_last>mapping_end)throw std::runtime_error("aligned expert window falls outside the mmap");
            auto& layer=t.weights.layer[l];layer.expert_file_base=(uint64_t)(aligned_first-mapping_begin);
            const size_t bytes=(size_t)(aligned_last-aligned_first);void* import_pointer=reinterpret_cast<void*>(aligned_first);
            if(anonymous){
                void* allocation=nullptr;int err=posix_memalign(&allocation,(size_t)alignment,bytes);
                if(err!=0||!allocation)throw std::runtime_error("posix_memalign failed for expert layer "+std::to_string(l)+" (errno="+std::to_string(err)+")");
                memcpy(allocation,import_pointer,bytes);
                layer.expert_host_allocation=allocation;layer.expert_host_allocation_size=bytes;import_pointer=allocation;
            }
            std::string label=std::string(anonymous?"anonymous expert layer ":"file-backed expert layer ")+std::to_string(l);
            layer.expert_file=vk.create_external_host_buffer(import_pointer,bytes,label.c_str());
            imported+=bytes;
            if(anonymous){madvise(reinterpret_cast<void*>(aligned_first),bytes,MADV_DONTNEED);fprintf(stderr,"\r[Expert RAM import] %d/%d layers, %.2f GiB pinned",l+1,t.config.layers,double(imported)/(1024.0*1024.0*1024.0));fflush(stderr);}
        }
    };

    size_t imported=0;
    try{attempt(false,imported);fprintf(stderr,"Imported 40 file-backed expert windows (%.2f GiB total) through VK_EXT_external_memory_host.\n",double(imported)/(1024.0*1024.0*1024.0));return true;}
    catch(const std::exception& e){fprintf(stderr,"File-backed expert import rejected (%s). Retrying with aligned anonymous RAM...\n",e.what());release_imports();}

    try{attempt(true,imported);madvise(t.mapping,t.mapping_size,MADV_DONTNEED);fprintf(stderr,"\nImported 40 anonymous expert windows (%.2f GiB pinned RAM) through VK_EXT_external_memory_host.\n",double(imported)/(1024.0*1024.0*1024.0));return true;}
    catch(const std::exception& e){fprintf(stderr,"\nAnonymous expert import rejected (%s); using staged expert streaming.\n",e.what());release_imports();return false;}
}

static void load_checkpoint36(Transformer36& t,const char* path,int ctx) {
    FILE* f=fopen(path,"rb");if(!f)throw std::runtime_error(std::string("cannot open ")+path);fseeko(f,0,SEEK_END);size_t file_size=(size_t)ftello(f);fseeko(f,0,SEEK_SET);
    uint32_t magic,ver;uint64_t nt,nkv;fread(&magic,4,1,f);fread(&ver,4,1,f);fread(&nt,8,1,f);fread(&nkv,8,1,f);if(magic!=GGUF_MAGIC||ver!=3)throw std::runtime_error("expected GGUF v3");
    uint32_t alignment=32;std::string arch;
    for(uint64_t i=0;i<nkv;i++){char* ks=gguf_string36(f);std::string key(ks);free(ks);uint32_t ty;fread(&ty,4,1,f);bool done=false;
        if(key=="tokenizer.ggml.tokens"){gguf_tokens=string_array36(f,ty);done=true;}else if(key=="tokenizer.ggml.merges"){gguf_merges=string_array36(f,ty);done=true;}
        else if(key=="general.architecture"&&ty==8){char* s=gguf_string36(f);arch=s;free(s);done=true;}
        else if(ty==4||ty==5||ty==10||ty==11){uint64_t v=scalar_u64_36(f,ty);done=true;auto& c=t.config;
            if(key=="general.alignment")alignment=(uint32_t)v;else if(key=="qwen35moe.block_count")c.layers=v;else if(key=="qwen35moe.context_length")c.seq=v;else if(key=="qwen35moe.embedding_length")c.dim=v;else if(key=="qwen35moe.attention.head_count")c.heads=v;else if(key=="qwen35moe.attention.head_count_kv")c.kv_heads=v;else if(key=="qwen35moe.attention.key_length")c.head_dim=v;else if(key=="qwen35moe.rope.dimension_count")c.rot_dim=v;else if(key=="qwen35moe.expert_count")c.experts=v;else if(key=="qwen35moe.expert_used_count")c.experts_used=v;else if(key=="qwen35moe.expert_feed_forward_length")c.expert_ff=v;else if(key=="qwen35moe.expert_shared_feed_forward_length")c.shared_ff=v;else if(key=="qwen35moe.full_attention_interval")c.full_interval=v;else if(key=="qwen35moe.ssm.conv_kernel")c.conv_kernel=v;else if(key=="qwen35moe.ssm.state_size")c.ssm_state=v;else if(key=="qwen35moe.ssm.group_count")c.ssm_groups=v;else if(key=="qwen35moe.ssm.time_step_rank")c.ssm_vheads=v;else if(key=="qwen35moe.ssm.inner_size")c.ssm_inner=v;}
        else if(ty==6){float v;fread(&v,4,1,f);done=true;if(key=="qwen35moe.rope.freq_base")t.config.rope_base=v;}
        if(!done)skip_value36(f,ty);
    }
    if(arch!="qwen35moe")throw std::runtime_error("GGUF architecture is '"+arch+"', expected qwen35moe");
    for(uint64_t i=0;i<nt;i++){char* n=gguf_string36(f);TensorInfo36 ti;ti.name=n;free(n);fread(&ti.n_dims,4,1,f);if(ti.n_dims>4)throw std::runtime_error("tensor has >4 dimensions");for(uint32_t d=0;d<ti.n_dims;d++)fread(&ti.dims[d],8,1,f);fread(&ti.type,4,1,f);fread(&ti.offset,8,1,f);t.tensors.emplace(ti.name,ti);}
    uint64_t h=(uint64_t)ftello(f);t.data_offset=(h+alignment-1)/alignment*alignment;
    size_t page=(size_t)sysconf(_SC_PAGESIZE);t.mapping_size=(file_size+page-1)/page*page;
    // Multiple GPU workers map the same inode. Clean expert pages are therefore
    // physically shared by the Linux page cache instead of copied per process.
    t.mapping=(uint8_t*)mmap(nullptr,t.mapping_size,PROT_READ,MAP_SHARED,fileno(f),0);fclose(f);if(t.mapping==MAP_FAILED)throw std::runtime_error("mmap failed");
    auto& c=t.config;auto emb_it=t.tensors.find("token_embd.weight");if(emb_it==t.tensors.end())throw std::runtime_error("missing tensor: token_embd.weight");c.vocab=(int)emb_it->second.dims[1];if(ctx>0)c.seq=std::min(c.seq,ctx);c.vocab_size=c.vocab;c.seq_len=c.seq;
    if(c.layers!=40||c.dim!=2048||c.experts!=256||c.experts_used!=8||c.expert_ff!=512||c.full_interval!=4)throw std::runtime_error("this build targets the exact Qwen3.6-35B-A3B layout");
    t.weights.layer.resize(c.layers);
    fprintf(stderr,"GGUF mapping: read-only shared file pages\n");
    fprintf(stderr,"Static upload staging: %.0f MiB maximum\n",double(upload_chunk_bytes36())/(1024.0*1024.0));
    fprintf(stderr,"Loading static weights to VRAM as FP16...\n");
    t.weights.token=upload_matrix36(t,"token_embd.weight");t.weights.output=upload_matrix36(t,"output.weight");t.weights.output_norm=upload_f32_36(t,"output_norm.weight");
    int as=0,rs=0;for(int l=0;l<c.layers;l++){auto& w=t.weights.layer[l];w.recurrent=((l+1)%c.full_interval)!=0;w.recur_slot=w.recurrent?rs++:-1;w.attn_slot=w.recurrent?-1:as++;std::string b="blk."+std::to_string(l)+".";
        w.attn_norm=upload_f32_36(t,b+"attn_norm.weight");w.post_norm=upload_f32_36(t,b+"post_attention_norm.weight");
        if(w.recurrent){w.qkv=upload_matrix36(t,b+"attn_qkv.weight");w.attn_gate=upload_matrix36(t,b+"attn_gate.weight");w.ssm_out=upload_matrix36(t,b+"ssm_out.weight");w.alpha=upload_matrix36(t,b+"ssm_alpha.weight",true);w.beta=upload_matrix36(t,b+"ssm_beta.weight",true);w.conv=upload_f32_36(t,b+"ssm_conv1d.weight");w.dt=upload_f32_36(t,b+"ssm_dt.bias");w.a=upload_f32_36(t,b+"ssm_a");w.ssm_norm=upload_f32_36(t,b+"ssm_norm.weight");}
        else{w.q=upload_matrix36(t,b+"attn_q.weight");w.k=upload_matrix36(t,b+"attn_k.weight");w.v=upload_matrix36(t,b+"attn_v.weight");w.o=upload_matrix36(t,b+"attn_output.weight");w.q_norm=upload_f32_36(t,b+"attn_q_norm.weight");w.k_norm=upload_f32_36(t,b+"attn_k_norm.weight");}
        w.router=upload_matrix36(t,b+"ffn_gate_inp.weight",true);w.sh_select=upload_matrix36(t,b+"ffn_gate_inp_shexp.weight",true);w.sh_gate=upload_matrix36(t,b+"ffn_gate_shexp.weight");w.sh_up=upload_matrix36(t,b+"ffn_up_shexp.weight");w.sh_down=upload_matrix36(t,b+"ffn_down_shexp.weight");w.exp_gate=expert_view36(t,b+"ffn_gate_exps.weight",w);w.exp_up=expert_view36(t,b+"ffn_up_exps.weight",w);w.exp_down=expert_view36(t,b+"ffn_down_exps.weight",w);
        if(w.exp_gate.type!=GGML_TYPE_IQ2_XXS||w.exp_up.type!=GGML_TYPE_IQ2_XXS||(w.exp_down.type!=GGML_TYPE_IQ2_S&&w.exp_down.type!=GGML_TYPE_IQ3_S))throw std::runtime_error("unexpected expert quant type at layer "+std::to_string(l));
        t.gate_cache_bytes=std::max(t.gate_cache_bytes,w.exp_gate.slice_bytes*(size_t)c.experts_used);
        t.up_cache_bytes=std::max(t.up_cache_bytes,w.exp_up.slice_bytes*(size_t)c.experts_used);
        t.down_cache_bytes=std::max(t.down_cache_bytes,w.exp_down.slice_bytes*(size_t)c.experts_used);
        fprintf(stderr,"\rStatic layer %d/%d",l+1,c.layers);
    }
    // Active-expert streaming is the default: route first, then DMA only the
    // eight selected expert slices into a small VRAM cache. Importing all
    // 8.65 GiB through GTT is optional because some RADV/RDNA2 combinations
    // accept the allocations but stall on their first shader access.
    const char* expertMode=getenv("QWEN36_EXPERT_MODE");
    const bool requestDirect=expertMode && strcmp(expertMode,"direct")==0;
    if(requestDirect){
        fprintf(stderr,"Importing expert memory windows (QWEN36_EXPERT_MODE=direct)...\n");
        t.direct_expert_map=import_expert_layers36(t);
    }else{
        t.direct_expert_map=false;
        fprintf(stderr,"Expert mode: staged active-expert DMA (8 routed experts per layer).\n");
    }
    if(!t.direct_expert_map)madvise(t.mapping,t.mapping_size,MADV_RANDOM);
    if(t.direct_expert_map){for(int l=0;l<c.layers;l++){auto& w=t.weights.layer[l];std::string b="blk."+std::to_string(l)+".";w.exp_gate=expert_view36(t,b+"ffn_gate_exps.weight",w);w.exp_up=expert_view36(t,b+"ffn_up_exps.weight",w);w.exp_down=expert_view36(t,b+"ffn_down_exps.weight",w);}}
    fprintf(stderr,"Loaded qwen35moe: %d layers, %d vocab, context %d; experts: %s\n",c.layers,c.vocab,c.seq,t.direct_expert_map?"direct host import":"staged copies");
}

static void alloc_state36(Transformer36& t){auto& c=t.config;auto& s=t.state;auto D=[&](size_t n){return vk.create_device_buffer(n*4);};
    s.x=D(2048);s.xb=D(2048);s.tmp2048=D(2048);s.qfull=D(8192);s.q=D(4096);s.k=D(512);s.v=D(512);s.attn=D(4096);s.score=D((size_t)16*c.seq);s.qkv=D(8192);s.z=D(4096);s.alpha=D(32);s.beta=D(32);s.core=D(4096);s.gdn_out=D(4096);s.router_logits=D(256);s.route_ids=vk.create_host_buffer(8*4);s.route_weights=D(8);s.expert_gate=D(8*512);s.expert_up=D(8*512);s.routed=D(2048);s.shared_gate=D(512);s.shared_up=D(512);s.shared_out=D(2048);s.shared_scalar=D(1);s.logits=D(c.vocab);s.probs=D(c.vocab);s.out_token=vk.create_host_buffer(4);s.key_cache=D((size_t)10*c.seq*512);s.value_cache=D((size_t)10*c.seq*512);s.conv_state=D((size_t)30*3*8192);s.delta_state=D((size_t)30*32*128*128);
    if(!t.direct_expert_map){s.expert_gate_stage=vk.create_host_buffer(t.gate_cache_bytes);s.expert_up_stage=vk.create_host_buffer(t.up_cache_bytes);s.expert_down_stage=vk.create_host_buffer(t.down_cache_bytes);s.expert_gate_cache=vk.create_device_buffer(t.gate_cache_bytes);s.expert_up_cache=vk.create_device_buffer(t.up_cache_bytes);s.expert_down_cache=vk.create_device_buffer(t.down_cache_bytes);}
    vk.clear_buffer(s.key_cache);vk.clear_buffer(s.value_cache);vk.clear_buffer(s.conv_state);vk.clear_buffer(s.delta_state);
}

static void mv16_36(DeviceTensor36& w,VulkanBuffer& x,VulkanBuffer& o,int accum=0,int off=0){PCMat36 p{w.k,w.n,accum,off};vk.dispatch(p36_mv16,{&o,&x,&w.b},&p,sizeof(p),mat_groups36(w.n),1,1);}
static void mv32_36(DeviceTensor36& w,VulkanBuffer& x,VulkanBuffer& o,int accum=0,int off=0){PCMat36 p{w.k,w.n,accum,off};vk.dispatch(p36_mv32,{&o,&x,&w.b},&p,sizeof(p),mat_groups36(w.n),1,1);}
static void barrier36(std::initializer_list<VulkanBuffer*> b){vk.compute_barrier(b);}

static void stage_active_experts36(Transformer36& t,const Layer36& w,int layer,bool trace) {
    auto& c=t.config;auto& s=t.state;
    vk.compute_to_host_barrier(s.route_ids);
    vk.end_commands();
    std::string waitLabel;
    if(trace)waitLabel="first token layer "+std::to_string(layer+1)+" router";
    auto gpuStart=std::chrono::steady_clock::now();
    vk.submit_and_wait(trace?waitLabel.c_str():nullptr);
    double gpuMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-gpuStart).count();

    int* ids=static_cast<int*>(s.route_ids.mapped);
    int selected[8];
    auto copyStart=std::chrono::steady_clock::now();
    for(int i=0;i<c.experts_used;i++){
        selected[i]=ids[i];
        if(selected[i]<0||selected[i]>=c.experts)throw std::runtime_error("router produced an invalid expert id");
        memcpy(static_cast<uint8_t*>(s.expert_gate_stage.mapped)+i*w.exp_gate.slice_bytes,w.exp_gate.host+(size_t)selected[i]*w.exp_gate.slice_bytes,w.exp_gate.slice_bytes);
        memcpy(static_cast<uint8_t*>(s.expert_up_stage.mapped)+i*w.exp_up.slice_bytes,w.exp_up.host+(size_t)selected[i]*w.exp_up.slice_bytes,w.exp_up.slice_bytes);
        memcpy(static_cast<uint8_t*>(s.expert_down_stage.mapped)+i*w.exp_down.slice_bytes,w.exp_down.host+(size_t)selected[i]*w.exp_down.slice_bytes,w.exp_down.slice_bytes);
        ids[i]=i; // the cache is densely packed in routing order
    }
    if(trace){
        double copyMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-copyStart).count();
        fprintf(stderr,"[First token] layer %d router %.1f ms; experts",layer+1,gpuMs);
        for(int i=0;i<c.experts_used;i++)fprintf(stderr," %d",selected[i]);
        fprintf(stderr,"; CPU pack %.1f ms\n",copyMs);
    }

    vk.begin_commands();
    vk.host_to_transfer_barrier({&s.expert_gate_stage,&s.expert_up_stage,&s.expert_down_stage});
    vk.copy_buffer_recorded(s.expert_gate_stage,s.expert_gate_cache,w.exp_gate.slice_bytes*(size_t)c.experts_used);
    vk.copy_buffer_recorded(s.expert_up_stage,s.expert_up_cache,w.exp_up.slice_bytes*(size_t)c.experts_used);
    vk.copy_buffer_recorded(s.expert_down_stage,s.expert_down_cache,w.exp_down.slice_bytes*(size_t)c.experts_used);
    vk.transfer_to_compute_barrier({&s.expert_gate_cache,&s.expert_up_cache,&s.expert_down_cache});
    vk.host_to_compute_barrier(s.route_ids);
}

static float* forward36(Transformer36& t,int token,int pos,bool need_logits=true,bool greedy=true){
    auto& c=t.config;auto& s=t.state;PC4 pe{token,c.dim,0,0};
    const char* traceEnv=getenv("QWEN36_TRACE_FIRST_TOKEN");
    const bool trace=pos==0&&traceEnv&&atoi(traceEnv)!=0;
    auto checkpoint=[&](const std::string& label){
        vk.end_commands();auto start=std::chrono::steady_clock::now();vk.submit_and_wait(label.c_str());
        double elapsedMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        const std::string prefix="first token ";
        fprintf(stderr,"[First token] %s %.1f ms\n",label.substr(prefix.size()).c_str(),elapsedMs);
        vk.begin_commands();
    };
    vk.begin_commands();vk.dispatch(p36_embed,{&s.x,&t.weights.token.b},&pe,12,(c.dim+255)/256,1,1);barrier36({&s.x});
    for(int l=0;l<c.layers;l++){
        auto& w=t.weights.layer[l];PCRms36 nr{c.dim,2,0,0,0};
        vk.dispatch(p36_rms,{&s.xb,&s.x,&w.attn_norm},&nr,sizeof(nr),1,1,1);barrier36({&s.xb});
        if(w.recurrent){
            mv16_36(w.qkv,s.xb,s.qkv);mv16_36(w.attn_gate,s.xb,s.z);mv32_36(w.alpha,s.xb,s.alpha);mv32_36(w.beta,s.xb,s.beta);
            barrier36({&s.qkv,&s.z,&s.alpha,&s.beta});PC4 pc{w.recur_slot,8192,0,0};
            vk.dispatch(p36_conv,{&s.qkv,&s.conv_state,&w.conv},&pc,sizeof(pc),(8192+255)/256,1,1);barrier36({&s.qkv,&s.conv_state});
            PC4 qn{16,128,2048,0};vk.dispatch(p36_qknorm,{&s.qkv},&qn,sizeof(qn),16,1,1);
            PC4 pp{32,0,0,0};vk.dispatch(p36_params,{&s.alpha,&s.beta,&w.a,&w.dt},&pp,sizeof(pp),1,1,1);barrier36({&s.qkv,&s.alpha,&s.beta});
            PC4 du{w.recur_slot,32,128,16};vk.dispatch(p36_delta,{&s.core,&s.qkv,&s.alpha,&s.beta,&s.delta_state},&du,sizeof(du),32,1,1);barrier36({&s.core,&s.delta_state});
            PC4 gn{32,128,0,0};vk.dispatch(p36_gnorm,{&s.gdn_out,&s.core,&s.z,&w.ssm_norm},&gn,sizeof(gn),32,1,1);barrier36({&s.gdn_out});
            mv16_36(w.ssm_out,s.gdn_out,s.tmp2048);
        }else{
            mv16_36(w.q,s.xb,s.qfull);mv16_36(w.k,s.xb,s.k);mv16_36(w.v,s.xb,s.v);barrier36({&s.qfull,&s.k,&s.v});
            PCQ36 qp{pos,c.heads,c.head_dim,c.rot_dim,c.rope_base};vk.dispatch(p36_qnorm,{&s.q,&s.qfull,&w.q_norm},&qp,sizeof(qp),c.heads,1,1);
            PCK36 kp{pos,c.seq,w.attn_slot,c.kv_heads,c.head_dim,c.rot_dim,c.rope_base};vk.dispatch(p36_knorm,{&s.k,&w.k_norm,&s.key_cache},&kp,sizeof(kp),c.kv_heads,1,1);
            PC4 vp{pos,c.seq,w.attn_slot,c.kv_heads*c.head_dim};vk.dispatch(p36_vstore,{&s.v,&s.value_cache},&vp,sizeof(vp),(c.kv_heads*c.head_dim+255)/256,1,1);
            barrier36({&s.q,&s.key_cache,&s.value_cache});PCA36 ap{pos,c.seq,w.attn_slot,c.kv_heads,c.heads/c.kv_heads,c.head_dim};
            vk.dispatch(p36_attn,{&s.attn,&s.score,&s.q,&s.qfull,&s.key_cache,&s.value_cache},&ap,sizeof(ap),c.heads,1,1);barrier36({&s.attn});
            mv16_36(w.o,s.attn,s.tmp2048);
        }
        barrier36({&s.tmp2048});
        if(trace)checkpoint("first token layer "+std::to_string(l+1)+" mixer");
        PCRms36 an{c.dim,2,0,0,0};
        vk.dispatch(p36_accum_norm,{&s.x,&s.tmp2048,&w.post_norm},&an,12,1,1,1);barrier36({&s.x,&s.tmp2048});
        mv32_36(w.router,s.tmp2048,s.router_logits);mv32_36(w.sh_select,s.tmp2048,s.shared_scalar);
        mv16_36(w.sh_gate,s.tmp2048,s.shared_gate);mv16_36(w.sh_up,s.tmp2048,s.shared_up);
        barrier36({&s.router_logits,&s.shared_scalar,&s.shared_gate,&s.shared_up});PC4 tk{c.experts,c.experts_used,0,0};
        vk.dispatch(p36_top8,{&s.router_logits,&s.route_ids,&s.route_weights},&tk,sizeof(tk),1,1,1);
        PC4 sm{c.shared_ff,0,0,0};vk.dispatch(p36_silu,{&s.shared_gate,&s.shared_up},&sm,sizeof(sm),(c.shared_ff+255)/256,1,1);
        barrier36({&s.route_ids,&s.route_weights,&s.shared_gate});

        VulkanBuffer* gate_weights=&w.exp_gate.b;VulkanBuffer* up_weights=&w.exp_up.b;VulkanBuffer* down_weights=&w.exp_down.b;
        int gate_base=w.exp_gate.base_byte,up_base=w.exp_up.base_byte,down_base=w.exp_down.base_byte;
        if(!t.direct_expert_map){
            stage_active_experts36(t,w,l,trace);
            gate_weights=&s.expert_gate_cache;up_weights=&s.expert_up_cache;down_weights=&s.expert_down_cache;
            gate_base=up_base=down_base=0;
        }else if(trace){
            checkpoint("first token layer "+std::to_string(l+1)+" router");
        }
        PC4 eg{gate_base,c.expert_ff,c.dim,c.experts_used};
        vk.dispatch(p36_exp_gu,{&s.expert_gate,&s.tmp2048,gate_weights,&s.route_ids},&eg,sizeof(eg),mat_groups36(c.experts_used*c.expert_ff),1,1);
        PC4 eu{up_base,c.expert_ff,c.dim,c.experts_used};
        vk.dispatch(p36_exp_gu,{&s.expert_up,&s.tmp2048,up_weights,&s.route_ids},&eu,sizeof(eu),mat_groups36(c.experts_used*c.expert_ff),1,1);
        barrier36({&s.expert_gate,&s.expert_up});PC4 em{c.experts_used*c.expert_ff,0,0,0};
        vk.dispatch(p36_silu,{&s.expert_gate,&s.expert_up},&em,sizeof(em),(c.experts_used*c.expert_ff+255)/256,1,1);barrier36({&s.expert_gate});
        PC4 ed{down_base,c.dim,c.expert_ff,c.experts_used};auto& dp=w.exp_down.type==GGML_TYPE_IQ2_S?p36_down2:p36_down3;
        vk.dispatch(dp,{&s.routed,&s.expert_gate,down_weights,&s.route_ids,&s.route_weights},&ed,sizeof(ed),mat_groups36(c.dim),1,1);barrier36({&s.routed});
        mv16_36(w.sh_down,s.shared_gate,s.shared_out);barrier36({&s.shared_out});PC4 ff{c.dim,0,0,0};
        vk.dispatch(p36_finish,{&s.x,&s.routed,&s.shared_out,&s.shared_scalar},&ff,sizeof(ff),(c.dim+255)/256,1,1);barrier36({&s.x});
        if(trace)checkpoint("first token layer "+std::to_string(l+1)+" experts");
    }
    PCRms36 fn{c.dim,2,0,0,0};vk.dispatch(p36_rms,{&s.xb,&s.x,&t.weights.output_norm},&fn,sizeof(fn),1,1,1);barrier36({&s.xb});
    if(need_logits){mv16_36(t.weights.output,s.xb,s.logits);barrier36({&s.logits});if(greedy){PC4 ar{c.vocab,0,0,0};vk.dispatch(pipe_argmax,{&s.logits,&s.out_token},&ar,4,1,1,1);vk.compute_to_host_barrier(s.out_token);}}
    vk.end_commands();
    std::string finalLabel="first token final projection";
    vk.submit_and_wait(trace?finalLabel.c_str():nullptr);return nullptr;
}

static void reset36(Transformer36& t){vk.clear_buffer(t.state.key_cache);vk.clear_buffer(t.state.value_cache);vk.clear_buffer(t.state.conv_state);vk.clear_buffer(t.state.delta_state);}

using Transformer = Transformer36;
struct PC_Softmax { int n; float temperature; };
struct PC_Multinomial { int n; float coin; };

static float* forward(Transformer* t,int token,int pos,bool need_logits=true,bool greedy=true){return forward36(*t,token,pos,need_logits,greedy);}
static void build_transformer(Transformer* t,char* path,int ctx){load_checkpoint36(*t,path,ctx);alloc_state36(*t);}
static void reset_transformer_kv(Transformer* t){reset36(*t);}

static void free_transformer(Transformer* t){
    auto db=[](VulkanBuffer& b){vk.destroy_buffer(b);};
    db(t->weights.token.b);db(t->weights.output.b);db(t->weights.output_norm);
    for(auto& w:t->weights.layer){db(w.expert_file);if(w.expert_host_allocation)free(w.expert_host_allocation);w.expert_host_allocation=nullptr;db(w.attn_norm);db(w.post_norm);db(w.q_norm);db(w.k_norm);destroy_dt36(w.q);destroy_dt36(w.k);destroy_dt36(w.v);destroy_dt36(w.o);destroy_dt36(w.qkv);destroy_dt36(w.attn_gate);destroy_dt36(w.ssm_out);destroy_dt36(w.alpha);destroy_dt36(w.beta);destroy_dt36(w.router);destroy_dt36(w.sh_gate);destroy_dt36(w.sh_up);destroy_dt36(w.sh_down);destroy_dt36(w.sh_select);db(w.conv);db(w.dt);db(w.a);db(w.ssm_norm);}
    auto& s=t->state;db(s.x);db(s.xb);db(s.tmp2048);db(s.qfull);db(s.q);db(s.k);db(s.v);db(s.attn);db(s.score);db(s.qkv);db(s.z);db(s.alpha);db(s.beta);db(s.core);db(s.gdn_out);db(s.router_logits);db(s.route_ids);db(s.route_weights);db(s.expert_gate);db(s.expert_up);db(s.routed);db(s.shared_gate);db(s.shared_up);db(s.shared_out);db(s.shared_scalar);db(s.logits);db(s.probs);db(s.out_token);db(s.key_cache);db(s.value_cache);db(s.conv_state);db(s.delta_state);db(s.expert_gate_stage);db(s.expert_up_stage);db(s.expert_down_stage);db(s.expert_gate_cache);db(s.expert_up_cache);db(s.expert_down_cache);
    if(t->mapping&&t->mapping!=MAP_FAILED)munmap(t->mapping,t->mapping_size);
    t->mapping=nullptr;
}

// Sampling

typedef struct { float prob; int index; } ProbIndex;
typedef struct { int vocab_size; ProbIndex* probindex; float temperature; float topp; unsigned long long rng_state; } Sampler;

int sample_argmax(float* probabilities, int n) {
    int max_i = 0; float max_p = probabilities[0];
    for (int i = 1; i < n; i++) { if (probabilities[i] > max_p) { max_i = i; max_p = probabilities[i]; } }
    return max_i;
}

int sample_mult(float* probabilities, int n, float coin) {
    float cdf = 0;
    for (int i = 0; i < n; i++) { cdf += probabilities[i]; if (coin < cdf) return i; }
    return n - 1;
}

int compare(const void* a, const void* b) {
    ProbIndex* a_ = (ProbIndex*)a; ProbIndex* b_ = (ProbIndex*)b;
    if (a_->prob > b_->prob) return -1;
    if (a_->prob < b_->prob) return 1;
    return 0;
}

int sample_topp(float* probabilities, int n, float topp, ProbIndex* probindex, float coin) {
    int n0 = 0;
    const float cutoff = (1.0f - topp) / (n - 1);
    for (int i = 0; i < n; i++) { if (probabilities[i] >= cutoff) { probindex[n0].index = i; probindex[n0].prob = probabilities[i]; n0++; } }
    qsort(probindex, n0, sizeof(ProbIndex), compare);
    float cumulative_prob = 0; int last_idx = n0 - 1;
    for (int i = 0; i < n0; i++) { cumulative_prob += probindex[i].prob; if (cumulative_prob > topp) { last_idx = i; break; } }
    float r = coin * cumulative_prob; float cdf = 0;
    for (int i = 0; i <= last_idx; i++) { cdf += probindex[i].prob; if (r < cdf) return probindex[i].index; }
    return probindex[last_idx].index;
}

void build_sampler(Sampler* sampler, int vocab_size, float temperature, float topp, unsigned long long rng_seed) {
    sampler->vocab_size = vocab_size; sampler->temperature = temperature; sampler->topp = topp; sampler->rng_state = rng_seed;
    sampler->probindex = (ProbIndex*)malloc(sampler->vocab_size * sizeof(ProbIndex));
}

void free_sampler(Sampler* sampler) { free(sampler->probindex); }

unsigned int random_u32(unsigned long long* state) {
    *state ^= *state >> 12; *state ^= *state << 25; *state ^= *state >> 27;
    return (*state * 0x2545F4914F6CDD1Dull) >> 32;
}

float random_f32(unsigned long long* state) { return (random_u32(state) >> 8) / 16777216.0f; }

int sample(Sampler* sampler, float* logits) {
    if (sampler->temperature == 0) return sample_argmax(logits, sampler->vocab_size);
    for (int q = 0; q < sampler->vocab_size; q++) logits[q] /= sampler->temperature;
    
    // Simple softmax on CPU for sampling if needed, or we can just use the host side sample_mult
    float max_val = -1e20f;
    for(int i=0; i<sampler->vocab_size; i++) if(logits[i] > max_val) max_val = logits[i];
    float sum = 0.0f;
    for(int i=0; i<sampler->vocab_size; i++) { logits[i] = expf(logits[i] - max_val); sum += logits[i]; }
    for(int i=0; i<sampler->vocab_size; i++) logits[i] /= sum;

    float coin = random_f32(&sampler->rng_state);
    if (sampler->topp <= 0 || sampler->topp >= 1) return sample_mult(logits, sampler->vocab_size, coin);
    return sample_topp(logits, sampler->vocab_size, sampler->topp, sampler->probindex, coin);
}

int sample_current(Transformer* transformer, Sampler* sampler) {
    State36* state = &transformer->state;
    if (sampler->temperature == 0.0f) {
        return *(volatile int*)state->out_token.mapped;
    }

    // Match the fast HIP path: softmax and multinomial sampling stay on-device.
    // The HIP gpu_sample() path does not apply top-p, so neither does this path.
    float coin = random_f32(&sampler->rng_state);
    vk.begin_commands();
    PC_Softmax pc_softmax = {sampler->vocab_size, sampler->temperature};
    vk.dispatch(pipe_softmax, {&state->logits, &state->probs},
                &pc_softmax, sizeof(pc_softmax), 1, 1, 1);
    vk.compute_barrier({&state->probs});
    PC_Multinomial pc_multinomial = {sampler->vocab_size, coin};
    vk.dispatch(pipe_multinomial, {&state->probs, &state->out_token},
                &pc_multinomial, sizeof(pc_multinomial), 1, 1, 1);
    vk.compute_to_host_barrier(state->out_token);
    vk.end_commands();
    vk.submit_and_wait();
    return *(volatile int*)state->out_token.mapped;
}

// ----------------------------------------------------------------------------
// Generation

bool is_stop_token(int token) { return token == im_end_id || token == endoftext_id; }

// This must match tokenizer.chat_template in the Qwen3.6 GGUF.  Qwen3.6 does
// not start generation immediately after the assistant header: the template
// pre-fills the opening thinking tag (or a closed empty thinking block when
// thinking is disabled).  Omitting it puts the model outside the conversation
// format it was instruction-tuned on and can produce special-token loops.
static const char* assistant_generation_prompt36() {
    const char* disable = getenv("QWEN36_DISABLE_THINKING");
    return disable && atoi(disable) != 0
        ? "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        : "<|im_start|>assistant\n<think>\n";
}

double generate(Transformer* transformer, Tokenizer* tokenizer, Sampler* sampler, char* prompt, int max_new_tokens, int* current_pos_ptr, int* root_ptr) {
    int cache_pos = *current_pos_ptr; int root = *root_ptr;

    if (prompt != NULL) {
        int num_prompt_tokens = 0;
        int* prompt_tokens = (int*)malloc((strlen(prompt) + 3) * sizeof(int));
        encode(tokenizer, prompt, prompt_tokens, &num_prompt_tokens, 0);
        if (num_prompt_tokens < 1) { fprintf(stderr, "Empty prompt\n"); exit(EXIT_FAILURE); }
        if (cache_pos + num_prompt_tokens >= transformer->config.seq_len) {
            free(prompt_tokens);
            fprintf(stderr, "Prompt exceeds the selected context length\n");
            exit(EXIT_FAILURE);
        }
        fprintf(stderr,"[Prefill] Processing %d tokens...\n",num_prompt_tokens);
        auto prefill_start=std::chrono::high_resolution_clock::now();
        for (int i = 0; i < num_prompt_tokens; ++i) {
            forward(transformer, prompt_tokens[i], cache_pos + i,
                    i == num_prompt_tokens - 1, sampler->temperature == 0.0f);
            if((i+1)%4==0||i+1==num_prompt_tokens){fprintf(stderr,"\r[Prefill] %d/%d",i+1,num_prompt_tokens);fflush(stderr);}
        }
        auto prefill_end=std::chrono::high_resolution_clock::now();
        double prefill_seconds=std::chrono::duration<double>(prefill_end-prefill_start).count();
        fprintf(stderr,"\r[Prefill] Done in %.2fs (%.2f tok/s)          \n",prefill_seconds,num_prompt_tokens/std::max(prefill_seconds,1e-9));
        cache_pos += num_prompt_tokens;
        root = sample_current(transformer, sampler);
        free(prompt_tokens);
    }

    int emitted = 0;
    double total_forward_time = 0.0;
    int forward_iters = 0;
    
    auto gen_start = std::chrono::high_resolution_clock::now();
    while (emitted < max_new_tokens) {
        if (is_stop_token(root)) break;
        if (cache_pos >= transformer->config.seq_len) break;
        char* s = decode_token_id(root); printf("%s", s); fflush(stdout); free(s); emitted++;
        
        auto t0 = std::chrono::high_resolution_clock::now();
        forward(transformer, root, cache_pos, true, sampler->temperature == 0.0f); cache_pos++;
        root = sample_current(transformer, sampler);
        auto t1 = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> forward_ms = t1 - t0;
        total_forward_time += forward_ms.count();
        forward_iters++;
    }
    auto gen_end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> gen_elapsed = gen_end - gen_start;
    printf("\n");
    double tps = 0.0;
    if (emitted > 0) { tps = emitted / gen_elapsed.count(); printf("[Speed: %.2f tokens/sec, %d tokens]\n", tps, emitted); }
    if (forward_iters > 0) {
        fprintf(stderr, "[Debug Baseline] Avg target forward time: %.2f ms\n", total_forward_time / forward_iters);
    }
    *current_pos_ptr = cache_pos; *root_ptr = root;
    return tps;
}

// ----------------------------------------------------------------------------
// Chat Mode

void chat(Transformer* transformer, Tokenizer* tokenizer, Sampler* sampler, int max_new_tokens) {
    int current_pos = 0; int root = -1; char line[1024];
    printf("Entering chat mode. Type 'exit' to quit.\n\n");

    while (true) {
        printf("user> "); fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        line[strcspn(line, "\r\n")] = '\0';
        if (strcmp(line, "exit") == 0) break;
        if (strlen(line) == 0) continue;

        char rendered_prompt[PROMPT_BUFFER_SIZE];
        snprintf(rendered_prompt, PROMPT_BUFFER_SIZE, "<|im_start|>user\n%s<|im_end|>\n%s",
                 line, assistant_generation_prompt36());

        int num_prompt_tokens = 0;
        int* prompt_tokens = (int*)malloc((strlen(rendered_prompt) + 3) * sizeof(int));
        encode(tokenizer, rendered_prompt, prompt_tokens, &num_prompt_tokens, 0);
        if (num_prompt_tokens < 1) { free(prompt_tokens); continue; }

        fprintf(stderr,"[Prefill] Processing %d tokens...\n",num_prompt_tokens);
        auto prefill_start=std::chrono::high_resolution_clock::now();
        for (int i = 0; i < num_prompt_tokens; ++i) {
            forward(transformer, prompt_tokens[i], current_pos + i,
                    i == num_prompt_tokens - 1, sampler->temperature == 0.0f);
            if((i+1)%4==0||i+1==num_prompt_tokens){fprintf(stderr,"\r[Prefill] %d/%d",i+1,num_prompt_tokens);fflush(stderr);}
        }
        auto prefill_end=std::chrono::high_resolution_clock::now();
        double prefill_seconds=std::chrono::duration<double>(prefill_end-prefill_start).count();
        fprintf(stderr,"\r[Prefill] Done in %.2fs (%.2f tok/s)          \n",prefill_seconds,num_prompt_tokens/std::max(prefill_seconds,1e-9));
        current_pos += num_prompt_tokens;
        root = sample_current(transformer, sampler);

        printf("assistant> "); fflush(stdout);
        generate(transformer, tokenizer, sampler, NULL, max_new_tokens, &current_pos, &root);
        free(prompt_tokens);
        printf("\n\n");

        if (current_pos + max_new_tokens > transformer->config.seq_len) {
            printf("[Context window full, resetting...]\n");
            current_pos = 0;
            reset_transformer_kv(transformer);
        }
    }
}

// ----------------------------------------------------------------------------
// CLI

static void worker_start_barrier36() {
#if !defined _WIN32
    const char* ready_path=getenv("QWEN36_READY_FILE");
    const char* start_path=getenv("QWEN36_START_FILE");
    if(ready_path&&*ready_path){
        FILE* ready=fopen(ready_path,"w");
        if(!ready)throw std::runtime_error(std::string("cannot create worker ready file: ")+ready_path);
        fprintf(ready,"%ld\n",(long)getpid());
        if(fclose(ready)!=0)throw std::runtime_error(std::string("cannot finish worker ready file: ")+ready_path);
        fprintf(stderr,"Worker initialized; ready marker: %s\n",ready_path);
    }
    if(start_path&&*start_path){
        fprintf(stderr,"Worker waiting for start marker: %s\n",start_path);
        while(access(start_path,F_OK)!=0)usleep(10000);
        fprintf(stderr,"Worker start released.\n");
    }
#endif
}

void error_usage() {
    fprintf(stderr, "Usage:   runq36_vk Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf [options]\n");
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  -t <float> temperature\n  -p <float> top-p\n  -s <int> seed\n");
    fprintf(stderr, "  -c <int> ctx window\n  -i <string> prompt\n");
    fprintf(stderr, "  -n <int> max new tokens\n  -m <int> chat mode\n");
    fprintf(stderr, "  -g <int> discrete GPU index (or QWEN_VK_DEVICE)\n");
    exit(EXIT_FAILURE);
}

int main(int argc, char* argv[]) {
    fprintf(stderr, "Qwen36 Vulkan build: staged-v6-dual-gpu-shared-ram-20260817\n");
    char* checkpoint_path = NULL;
    float temperature = 0.0f; float topp = 0.9f; char* prompt = NULL;
    unsigned long long rng_seed = 0;
    int ctx_length = 0; int max_new_tokens = 256;
    int chat_mode = 0; int gpu_index = -1;

    if (argc >= 2) checkpoint_path = argv[1]; else error_usage();

    for (int i = 2; i < argc; i += 2) {
        if (i + 1 >= argc) error_usage();
        if (argv[i][0] != '-' || strlen(argv[i]) != 2) error_usage();
        if (argv[i][1] == 't') temperature = atof(argv[i + 1]);
        else if (argv[i][1] == 'p') topp = atof(argv[i + 1]);
        else if (argv[i][1] == 's') rng_seed = atoi(argv[i + 1]);
        else if (argv[i][1] == 'c') ctx_length = atoi(argv[i + 1]);
        else if (argv[i][1] == 'i') prompt = argv[i + 1];
        else if (argv[i][1] == 'n') max_new_tokens = atoi(argv[i + 1]);
        else if (argv[i][1] == 'm') chat_mode = atoi(argv[i + 1]);
        else if (argv[i][1] == 'g') {
            char* end=nullptr;long parsed=strtol(argv[i+1],&end,10);
            if(!end||*end!='\0'||parsed<0||parsed>INT_MAX)error_usage();
            gpu_index=(int)parsed;
        }
        else error_usage();
    }

    if (ctx_length == 0) ctx_length = 4096;
    if (rng_seed <= 0) rng_seed = (unsigned int)time(NULL);
    if (temperature < 0) temperature = 0;
    if (topp < 0 || 1.0 < topp) topp = 0.9;

    try {
        vk.init(gpu_index);
        uint32_t sg32 = vk.forceSubgroup32 ? 32u : 0u;
        p36_rms = vk.create_pipeline(glsl_rmsnorm,20,3);
        p36_accum_norm = vk.create_pipeline(glsl_accum_rmsnorm,12,3);
        p36_mv16 = vk.create_pipeline(glsl_matvec_f16,16,3,sg32);
        p36_mv32 = vk.create_pipeline(glsl_matvec_f32,16,3,sg32);
        p36_embed = vk.create_pipeline(glsl_embed_f16,12,2);
        p36_qnorm = vk.create_pipeline(glsl_full_q_norm_rope,20,3);
        p36_knorm = vk.create_pipeline(glsl_full_k_norm_store,28,3);
        p36_vstore = vk.create_pipeline(glsl_full_v_store,16,2);
        p36_attn = vk.create_pipeline(glsl_full_attention_gated,24,6);
        p36_conv = vk.create_pipeline(glsl_gdn_conv,16,3);
        p36_qknorm = vk.create_pipeline(glsl_gdn_qk_norm,16,1);
        p36_params = vk.create_pipeline(glsl_gdn_params,16,4);
        p36_delta = vk.create_pipeline(glsl_gdn_update,16,5);
        p36_gnorm = vk.create_pipeline(glsl_gdn_norm_gate,16,4);
        p36_top8 = vk.create_pipeline(glsl_top8,16,3);
        p36_silu = vk.create_pipeline(glsl_silu_mul,16,2);
        p36_finish = vk.create_pipeline(glsl_finish_ffn,16,4);

        std::string shader_dir = ".";
        if (const char* env = getenv("QWEN36_SHADER_DIR")) shader_dir = env;
        else { std::string exe=argv[0];size_t slash=exe.find_last_of('/');if(slash!=std::string::npos)shader_dir=exe.substr(0,slash); }
        std::string tables;
        try { tables=read_text_file(shader_dir+"/qwen36_iq_tables.glsl"); }
        catch (...) { tables=read_text_file("qwen36_iq_tables.glsl"); }
        std::string gu=build_expert_shader(tables,glsl_expert_gate_up_body,"EXPERT_IQ2XXS");
        std::string d2=build_expert_shader(tables,glsl_expert_down_body,"DOWN_IQ2S");
        std::string d3=build_expert_shader(tables,glsl_expert_down_body,"DOWN_IQ3S");
        p36_exp_gu=vk.create_pipeline(gu.c_str(),16,4,sg32);
        p36_down2=vk.create_pipeline(d2.c_str(),16,5,sg32);
        p36_down3=vk.create_pipeline(d3.c_str(),16,5,sg32);
        pipe_softmax = vk.create_pipeline(glsl_softmax, 8, 2);
        pipe_multinomial = vk.create_pipeline(glsl_multinomial, 8, 2);
        pipe_argmax = vk.create_pipeline(glsl_argmax, 4, 2);
    } catch (std::exception& e) {
        fprintf(stderr, "Vulkan initialization failed: %s\n", e.what());
        return 1;
    }

    Transformer transformer;
    try { build_transformer(&transformer, checkpoint_path, ctx_length); }
    catch (const std::exception& e) { fprintf(stderr,"Model load failed: %s\n",e.what());return 1; }

    Tokenizer tokenizer;
    build_tokenizer(&tokenizer);
    fprintf(stderr, "Generation template: %s\n",
            getenv("QWEN36_DISABLE_THINKING") && atoi(getenv("QWEN36_DISABLE_THINKING")) != 0
                ? "thinking disabled (closed empty think block)"
                : "thinking enabled (prefilled <think>)");

    Sampler sampler;
    build_sampler(&sampler, transformer.config.vocab_size, temperature, topp, rng_seed);
    try { worker_start_barrier36(); }
    catch (const std::exception& e) { fprintf(stderr,"Worker synchronization failed: %s\n",e.what());return 1; }

    if (chat_mode) {
        chat(&transformer, &tokenizer, &sampler, max_new_tokens);
    } else {
        char rendered_prompt[PROMPT_BUFFER_SIZE];
        snprintf(rendered_prompt, PROMPT_BUFFER_SIZE,
                 "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                 "<|im_start|>user\n%s<|im_end|>\n%s",
                 prompt ? prompt : "Do we perceive reality or a construct of our minds?",
                 assistant_generation_prompt36());

        int current_pos = 0; int root = -1;
        generate(&transformer, &tokenizer, &sampler, rendered_prompt, max_new_tokens, &current_pos, &root);
    }

    free_sampler(&sampler);
    free_transformer(&transformer);
    return 0;
}
