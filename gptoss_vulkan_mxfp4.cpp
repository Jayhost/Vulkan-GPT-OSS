#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <climits>
#include <cctype>
#include <cerrno>
#include <fcntl.h>
#include <sstream>
#include <ctime>
#include <chrono>
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <map>
#include <memory>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <vulkan/vulkan.h>
#include <shaderc/shaderc.hpp>
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#if defined(_WIN32)
#error "This first port uses mmap and currently targets Linux."
#else
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#endif

// GPT-OSS Vulkan single-token inference from the official SafeTensor checkpoint.
// Targets both OpenAI original/ and Hugging Face Transformers SafeTensor naming, using native mixed BF16/MXFP4 weights.
// Build:
//   g++ -O3 -DNDEBUG -std=c++17 gptoss_vulkan_mxfp4.cpp -o gptoss_vk \
//       $(pkg-config --cflags --libs vulkan shaderc libpcre2-8)
// Examples (both official SafeTensor layouts are accepted):
//   ./gptoss_vk -m /models/gpt-oss-20b/original -c 4096 -n 512 -t 0.7 -p "Explain Vulkan subgroups"
//   ./gptoss_vk -m /models/gpt-oss-20b          -c 4096 -n 512 -t 0.7 -p "Explain Vulkan subgroups"
//
// This is a correctness-first port of the Qwen staged-expert design. Dense BF16 tensors live
// in VRAM. Native MXFP4 experts stay mmap'ed and only the routed top-4 slices are DMA'd per layer.

namespace fs = std::filesystem;

// -----------------------------------------------------------------------------
// Tiny JSON parser (enough for config.json, tokenizer.json, and SafeTensor headers)

struct JValue {
    enum Type { NUL, BOOL, NUMBER, STRING, ARRAY, OBJECT } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JValue> arr;
    std::unordered_map<std::string, JValue> obj;

    const JValue& at(const std::string& k) const {
        auto it = obj.find(k);
        if (it == obj.end()) throw std::runtime_error("JSON key missing: " + k);
        return it->second;
    }
    const JValue* find(const std::string& k) const {
        auto it = obj.find(k); return it == obj.end() ? nullptr : &it->second;
    }
    int as_int() const { return (int)llround(num); }
    int64_t as_i64() const { return (int64_t)llround(num); }
    double as_num() const { return num; }
    const std::string& as_string() const { return str; }
};

static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7f) out.push_back((char)cp);
    else if (cp <= 0x7ff) {
        out.push_back((char)(0xc0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
        out.push_back((char)(0xe0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back((char)(0x80 | (cp & 0x3f)));
    } else {
        out.push_back((char)(0xf0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3f)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back((char)(0x80 | (cp & 0x3f)));
    }
}

class JsonParser {
    const char* p_;
    const char* e_;
    void ws() { while (p_ < e_ && (unsigned char)*p_ <= ' ') ++p_; }
    [[noreturn]] void fail(const char* m) const { throw std::runtime_error(std::string("JSON parse error: ") + m); }
    bool take(char c) { ws(); if (p_ < e_ && *p_ == c) { ++p_; return true; } return false; }
    uint32_t hex4() {
        uint32_t v = 0;
        for (int i=0;i<4;i++) {
            if (p_>=e_) fail("truncated unicode escape");
            char c=*p_++; v <<= 4;
            if (c>='0'&&c<='9') v += c-'0';
            else if (c>='a'&&c<='f') v += 10+c-'a';
            else if (c>='A'&&c<='F') v += 10+c-'A';
            else fail("invalid unicode escape");
        }
        return v;
    }
    std::string string() {
        ws(); if (p_>=e_ || *p_!='\"') fail("expected string"); ++p_;
        std::string out;
        while (p_ < e_) {
            char c=*p_++;
            if (c=='\"') return out;
            if (c!='\\') { out.push_back(c); continue; }
            if (p_>=e_) fail("bad escape");
            char q=*p_++;
            switch(q) {
                case '\"': out.push_back('\"'); break; case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break; case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break; case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break; case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp=hex4();
                    if (cp>=0xd800 && cp<=0xdbff && p_+6<=e_ && p_[0]=='\\' && p_[1]=='u') {
                        p_+=2; uint32_t lo=hex4();
                        if (lo>=0xdc00 && lo<=0xdfff) cp=0x10000+((cp-0xd800)<<10)+(lo-0xdc00);
                    }
                    append_utf8(out,cp); break;
                }
                default: fail("unknown escape");
            }
        }
        fail("unterminated string");
    }
    JValue value() {
        ws(); if (p_>=e_) fail("unexpected EOF");
        if (*p_=='\"') { JValue v; v.type=JValue::STRING; v.str=string(); return v; }
        if (*p_=='{') {
            ++p_; JValue v; v.type=JValue::OBJECT; ws(); if (take('}')) return v;
            for (;;) {
                std::string k=string(); if (!take(':')) fail("expected colon");
                v.obj.emplace(std::move(k), value());
                if (take('}')) return v; if (!take(',')) fail("expected comma");
            }
        }
        if (*p_=='[') {
            ++p_; JValue v; v.type=JValue::ARRAY; ws(); if (take(']')) return v;
            for (;;) { v.arr.push_back(value()); if (take(']')) return v; if (!take(',')) fail("expected comma"); }
        }
        if ((e_-p_)>=4 && !memcmp(p_,"true",4)) { p_+=4; JValue v;v.type=JValue::BOOL;v.b=true;return v; }
        if ((e_-p_)>=5 && !memcmp(p_,"false",5)) { p_+=5; JValue v;v.type=JValue::BOOL;return v; }
        if ((e_-p_)>=4 && !memcmp(p_,"null",4)) { p_+=4; return JValue{}; }
        char* end=nullptr; errno=0; double x=strtod(p_,&end); if (end==p_||errno==ERANGE) fail("invalid number");
        p_=end; JValue v;v.type=JValue::NUMBER;v.num=x;return v;
    }
public:
    JsonParser(const char* p,size_t n):p_(p),e_(p+n){}
    JValue parse(){JValue v=value();ws();if(p_!=e_)fail("trailing bytes");return v;}
};

static std::string slurp(const fs::path& p) {
    std::ifstream f(p, std::ios::binary); if(!f) throw std::runtime_error("cannot open "+p.string());
    f.seekg(0,std::ios::end); size_t n=(size_t)f.tellg(); f.seekg(0);
    std::string s(n,'\0'); f.read(s.data(),(std::streamsize)n); return s;
}
static JValue read_json(const fs::path& p){std::string s=slurp(p);return JsonParser(s.data(),s.size()).parse();}

// -----------------------------------------------------------------------------
// Exact HF ByteLevel-BPE tokenizer path for GPT-OSS / o200k_harmony.
// tokenizer.json supplies vocab + merge list; PCRE2 enforces o200k regex boundaries.

class HarmonyTokenizer {
    std::vector<std::string> vocab_;
    std::unordered_map<std::string,int> vocab_map_;
    std::unordered_map<uint64_t,int> pair_rank_;
    std::unordered_map<int,int> rank_merged_;
    std::unordered_map<std::string,int> specials_;
    std::unordered_map<int,std::string> special_by_id_;
    std::string byte_u_[256];
    std::unordered_map<std::string,int> u_byte_;
    pcre2_code* regex_ = nullptr;

    static uint64_t key(int a,int b){return ((uint64_t)(uint32_t)a<<32)|(uint32_t)b;}
    void init_byte_unicode() {
        std::vector<int> bs;
        for(int b=33;b<=126;b++)bs.push_back(b); for(int b=161;b<=172;b++)bs.push_back(b); for(int b=174;b<=255;b++)bs.push_back(b);
        std::vector<int> cs=bs; int n=0;
        for(int b=0;b<256;b++) if(std::find(bs.begin(),bs.end(),b)==bs.end()){bs.push_back(b);cs.push_back(256+n++);} 
        for(size_t i=0;i<bs.size();i++){std::string s;append_utf8(s,(uint32_t)cs[i]);byte_u_[bs[i]]=s;u_byte_[s]=bs[i];}
    }
    std::vector<int> bpe_piece(const std::string& raw) const {
        struct Node{int id,prev,next;bool on;}; std::vector<Node> a; a.reserve(raw.size()); int last=-1;
        for(unsigned char b: raw){auto it=vocab_map_.find(byte_u_[b]);if(it==vocab_map_.end())throw std::runtime_error("tokenizer byte missing from vocab");int i=(int)a.size();a.push_back({it->second,last,-1,true});if(last>=0)a[last].next=i;last=i;}
        using E=std::pair<int,int>; std::priority_queue<E,std::vector<E>,std::greater<E>> pq;
        auto rank=[&](int i){if(i<0||!a[i].on||a[i].next<0||!a[a[i].next].on)return INT_MAX;auto it=pair_rank_.find(key(a[i].id,a[a[i].next].id));return it==pair_rank_.end()?INT_MAX:it->second;};
        for(int i=0;i<(int)a.size();i++){int r=rank(i);if(r!=INT_MAX)pq.push({r,i});}
        while(!pq.empty()){
            auto [r,i]=pq.top();pq.pop(); if(i<0||!a[i].on)continue;int j=a[i].next;if(j<0||!a[j].on)continue;
            auto it=pair_rank_.find(key(a[i].id,a[j].id));if(it==pair_rank_.end()||it->second!=r)continue;
            auto mi=rank_merged_.find(r);if(mi==rank_merged_.end())continue; a[i].id=mi->second;a[j].on=false;int nx=a[j].next;a[i].next=nx;if(nx>=0)a[nx].prev=i;
            int rr=rank(i);if(rr!=INT_MAX)pq.push({rr,i});int pr=a[i].prev;rr=rank(pr);if(rr!=INT_MAX)pq.push({rr,pr});
        }
        std::vector<int> out;if(a.empty())return out;for(int i=0;i>=0;i=a[i].next)if(a[i].on)out.push_back(a[i].id);return out;
    }
    void encode_normal(const std::string& text,std::vector<int>& out) const {
        if(text.empty())return;
        pcre2_match_data* md=pcre2_match_data_create_from_pattern(regex_,nullptr);PCRE2_SIZE off=0;PCRE2_SIZE n=text.size();
        while(off<n){int rc=pcre2_match(regex_,(PCRE2_SPTR)text.data(),n,off,0,md,nullptr);if(rc<0){auto z=bpe_piece(text.substr(off));out.insert(out.end(),z.begin(),z.end());break;}
            PCRE2_SIZE* ov=pcre2_get_ovector_pointer(md);if(ov[0]>off){auto z=bpe_piece(text.substr(off,ov[0]-off));out.insert(out.end(),z.begin(),z.end());}
            auto z=bpe_piece(text.substr(ov[0],ov[1]-ov[0]));out.insert(out.end(),z.begin(),z.end());off=ov[1];if(ov[1]==ov[0])off++;
        } pcre2_match_data_free(md);
    }
public:
    ~HarmonyTokenizer(){if(regex_)pcre2_code_free(regex_);}
    void load(const fs::path& path) {
        init_byte_unicode(); JValue root=read_json(path); const JValue& model=root.at("model"); const JValue& vv=model.at("vocab");
        int vmax=-1;for(auto& kv:vv.obj)vmax=std::max(vmax,kv.second.as_int());vocab_.resize((size_t)vmax+1);
        vocab_map_.reserve(vv.obj.size()*2);for(auto& kv:vv.obj){int id=kv.second.as_int();vocab_[id]=kv.first;vocab_map_.emplace(kv.first,id);} 
        const JValue& merges=model.at("merges");int r=0;pair_rank_.reserve(merges.arr.size()*2);rank_merged_.reserve(merges.arr.size());
        for(const JValue& m:merges.arr){std::string l,rr;if(m.type==JValue::STRING){size_t sp=m.str.find(' ');if(sp==std::string::npos){r++;continue;}l=m.str.substr(0,sp);rr=m.str.substr(sp+1);}else if(m.type==JValue::ARRAY&&m.arr.size()==2){l=m.arr[0].str;rr=m.arr[1].str;}else{r++;continue;}
            auto a=vocab_map_.find(l),b=vocab_map_.find(rr),c=vocab_map_.find(l+rr);if(a!=vocab_map_.end()&&b!=vocab_map_.end()&&c!=vocab_map_.end()){pair_rank_[key(a->second,b->second)]=r;rank_merged_[r]=c->second;}r++;}
        if(const JValue* ad=root.find("added_tokens")){for(const JValue& v:ad->arr){const JValue* c=v.find("content");const JValue* id=v.find("id");const JValue* sp=v.find("special");if(c&&id&&(!sp||sp->b)){specials_[c->str]=id->as_int();special_by_id_[id->as_int()]=c->str;if(id->as_int()>=(int)vocab_.size())vocab_.resize((size_t)id->as_int()+1);if(vocab_[id->as_int()].empty())vocab_[id->as_int()]=c->str;}}}
        // Official o200k_base pattern used by o200k_harmony.
        const char* pat = R"PCRE([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)PCRE";
        int ec=0;PCRE2_SIZE eo=0;regex_=pcre2_compile((PCRE2_SPTR)pat,PCRE2_ZERO_TERMINATED,PCRE2_UTF|PCRE2_UCP,&ec,&eo,nullptr);if(!regex_)throw std::runtime_error("PCRE2 failed compiling o200k pattern");
        const char* required[] = {"<|endoftext|>","<|return|>","<|channel|>","<|start|>","<|end|>","<|message|>"};
        for(const char* q: required) if(!specials_.count(q)) throw std::runtime_error(std::string("Harmony special token missing from tokenizer.json: ")+q);
        fprintf(stderr,"Tokenizer: %zu ids, %zu merges, %zu special tokens\n",vocab_.size(),pair_rank_.size(),specials_.size());
    }
    std::vector<int> encode(const std::string& text) const {
        std::vector<int> out;size_t pos=0;
        while(pos<text.size()){
            size_t best=std::string::npos;const std::string* bst=nullptr;int bid=-1;
            for(auto& kv:specials_){size_t q=text.find(kv.first,pos);if(q<best){best=q;bst=&kv.first;bid=kv.second;}}
            if(!bst){encode_normal(text.substr(pos),out);break;} if(best>pos)encode_normal(text.substr(pos,best-pos),out);out.push_back(bid);pos=best+bst->size();
        } return out;
    }
    std::string decode_one(int id) const {
        auto si=special_by_id_.find(id);if(si!=special_by_id_.end())return si->second;if(id<0||id>=(int)vocab_.size())return "";const std::string& s=vocab_[id];std::string out;
        for(size_t i=0;i<s.size();){bool hit=false;for(int len=1;len<=4&&i+len<=s.size();len++){auto it=u_byte_.find(s.substr(i,len));if(it!=u_byte_.end()){out.push_back((char)it->second);i+=len;hit=true;break;}}if(!hit)out.push_back(s[i++]);}return out;
    }
    std::string decode(const std::vector<int>& ids) const {std::string s;for(int id:ids)s+=decode_one(id);return s;}
    int special(const std::string& s) const {auto it=specials_.find(s);return it==specials_.end()?-1:it->second;}
    bool is_special(int id) const { return special_by_id_.find(id)!=special_by_id_.end(); }
    int vocab_size() const { return (int)vocab_.size(); }
};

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
        std::array<uint64_t, 12> buffers{};
        std::array<uint64_t, 12> offsets{};
        std::array<uint64_t, 12> ranges{};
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
        const char* globalBarrierEnv = getenv("GPTOSS_VK_GLOBAL_BARRIERS");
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
            if (const char* env = getenv("GPTOSS_VK_DEVICE")) {
                char* end = nullptr;
                long parsed = strtol(env, &end, 10);
                if (!end || *end != '\0' || parsed < 0 || parsed > INT_MAX) {
                    throw std::runtime_error("GPTOSS_VK_DEVICE must be a non-negative integer");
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
            (subgroupProperties.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT) == 0 ||
            subgroupProperties.subgroupSize == 0 || subgroupProperties.subgroupSize > 256) {
            throw std::runtime_error("Compute subgroup arithmetic + ballot are required by the GPT-OSS subgroup kernels");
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
        const char* subgroupEnv = getenv("GPTOSS_VK_SUBGROUP");
        if (subgroupEnv && strcmp(subgroupEnv, "default") == 0) forceSubgroup32 = false;

        uint32_t q4SubgroupSize = forceSubgroup32 ? 32u : subgroupProperties.subgroupSize;
        if (q4SubgroupSize < 32u) throw std::runtime_error("GPT-OSS MXFP4 kernel requires Vulkan subgroup size >= 32");
        matmulRowsPerWorkgroup = (256u / q4SubgroupSize) * 4u;
        if (matmulRowsPerWorkgroup == 0) throw std::runtime_error("Invalid compute subgroup size");
        fprintf(stderr, "Vulkan default subgroup: %u; GPT-OSS subgroup: %u; rows/workgroup: %u\n",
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
        if (buffers.size() > 12) throw std::runtime_error("Descriptor buffer count exceeds the fixed cache key capacity");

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

        std::array<VkDescriptorBufferInfo, 12> bufferInfos{};
        std::array<VkWriteDescriptorSet, 12> writes{};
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
        if (buffers.size() == 0 || buffers.size() > 12) {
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
        std::array<VkBufferMemoryBarrier, 12> barriers{};
        uint32_t i = 0;
        for (VulkanBuffer* buffer : buffers) {
            barriers[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barriers[i].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barriers[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            barriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[i].buffer = buffer->handle;
            barriers[i].offset = buffer->descriptorOffset;
            barriers[i].size = buffer->descriptorRange ? buffer->descriptorRange : buffer->size;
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

    void copy_buffer_recorded(VulkanBuffer& source, VulkanBuffer& destination, VkDeviceSize bytes,
                              VkDeviceSize sourceOffset = 0, VkDeviceSize destinationOffset = 0) {
        if (sourceOffset + bytes > source.size || destinationOffset + bytes > destination.size) {
            throw std::runtime_error("copy_buffer_recorded range exceeds buffer");
        }
        VkBufferCopy copy{};
        copy.srcOffset = sourceOffset;
        copy.dstOffset = destinationOffset;
        copy.size = bytes;
        vkCmdCopyBuffer(cmdBuf, source.handle, destination.handle, 1, &copy);
    }

    void copy_buffer_recorded_regions(VulkanBuffer& source, VulkanBuffer& destination,
                                      const VkBufferCopy* regions, uint32_t count) {
        if (count == 0) return;
        for (uint32_t i = 0; i < count; ++i) {
            const VkBufferCopy& r = regions[i];
            if (r.srcOffset + r.size > source.size || r.dstOffset + r.size > destination.size) {
                throw std::runtime_error("copy_buffer_recorded_regions range exceeds buffer");
            }
        }
        vkCmdCopyBuffer(cmdBuf, source.handle, destination.handle, count, regions);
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

// -----------------------------------------------------------------------------
// SafeTensor mmap loader

struct MappedFile {
    fs::path path; int fd=-1; size_t size=0; uint8_t* map=nullptr;
    ~MappedFile(){if(map&&map!=MAP_FAILED)munmap(map,size);if(fd>=0)close(fd);}
    void open_ro(const fs::path& p){path=p;fd=::open(p.c_str(),O_RDONLY);if(fd<0)throw std::runtime_error("cannot open "+p.string());struct stat st{};if(fstat(fd,&st))throw std::runtime_error("fstat failed");size=(size_t)st.st_size;map=(uint8_t*)mmap(nullptr,size,PROT_READ,MAP_SHARED,fd,0);if(map==MAP_FAILED)throw std::runtime_error("mmap failed: "+p.string());}
};

struct STensor {
    std::string name,dtype; std::vector<int64_t> shape; size_t abs_begin=0,abs_end=0; MappedFile* file=nullptr;
    size_t nbytes()const{return abs_end-abs_begin;} const uint8_t* data()const{return file->map+abs_begin;}
    size_t nelem()const{size_t n=1;for(auto d:shape)n*=size_t(d);return n;}
};

class SafeTensorSet {
    std::vector<std::unique_ptr<MappedFile>> files_;
public:
    std::unordered_map<std::string,STensor> tensors;
    void add_file(const fs::path& p){
        auto mf=std::make_unique<MappedFile>();mf->open_ro(p);if(mf->size<8)throw std::runtime_error("bad safetensor file");uint64_t hn=0;memcpy(&hn,mf->map,8);if(hn>mf->size-8)throw std::runtime_error("bad safetensor header length");
        JValue h=JsonParser((const char*)mf->map+8,(size_t)hn).parse();size_t data0=8+(size_t)hn;MappedFile* raw=mf.get();
        for(auto& kv:h.obj){if(kv.first=="__metadata__")continue;const JValue& x=kv.second;const JValue* dt=x.find("dtype"),*sh=x.find("shape"),*of=x.find("data_offsets");if(!dt||!sh||!of||of->arr.size()!=2)continue;STensor t;t.name=kv.first;t.dtype=dt->str;t.file=raw;for(auto& d:sh->arr)t.shape.push_back(d.as_i64());t.abs_begin=data0+(size_t)of->arr[0].as_i64();t.abs_end=data0+(size_t)of->arr[1].as_i64();if(t.abs_end>mf->size)throw std::runtime_error("tensor out of file: "+t.name);tensors.emplace(t.name,std::move(t));}
        fprintf(stderr,"Mapped %s (%zu tensors, %.2f GiB)\n",p.filename().c_str(),h.obj.size(),double(mf->size)/(1024.0*1024.0*1024.0));files_.push_back(std::move(mf));
    }
    void load(const fs::path& p){
        if(fs::is_regular_file(p)){add_file(p);return;}if(!fs::is_directory(p))throw std::runtime_error("model path is neither file nor directory");std::vector<fs::path> v;for(auto& e:fs::directory_iterator(p))if(e.is_regular_file()&&e.path().extension()==".safetensors")v.push_back(e.path());std::sort(v.begin(),v.end());if(v.empty())throw std::runtime_error("no .safetensors found in "+p.string());for(auto& f:v)add_file(f);
    }
    bool has(const std::string& n)const{return tensors.find(n)!=tensors.end();}
    const STensor& get(const std::string& n)const{auto it=tensors.find(n);if(it==tensors.end())throw std::runtime_error("missing SafeTensor: "+n);return it->second;}
};

static float fp16_to_f32(uint16_t h){uint32_t sign=(h>>15)&1,exp=(h>>10)&31,mant=h&1023,f;if(exp==0){if(mant==0)f=sign<<31;else{int e=-1;do{e++;mant<<=1;}while(!(mant&0x400));mant&=0x3ff;f=(sign<<31)|((uint32_t)(127-15-e)<<23)|(mant<<13);}}else if(exp==31)f=(sign<<31)|(0xff<<23)|(mant<<13);else f=(sign<<31)|((exp+112)<<23)|(mant<<13);float x;memcpy(&x,&f,4);return x;}
static float bf16_to_f32(uint16_t b){uint32_t u=(uint32_t)b<<16;float x;memcpy(&x,&u,4);return x;}

static std::vector<float> tensor_to_f32(const STensor& t){
    size_t n=t.nelem();std::vector<float> o(n);if(t.dtype=="BF16"){if(t.nbytes()!=n*2)throw std::runtime_error("BF16 size mismatch: "+t.name);auto p=(const uint16_t*)t.data();for(size_t i=0;i<n;i++)o[i]=bf16_to_f32(p[i]);}
    else if(t.dtype=="F16"){auto p=(const uint16_t*)t.data();for(size_t i=0;i<n;i++)o[i]=fp16_to_f32(p[i]);}
    else if(t.dtype=="F32"){memcpy(o.data(),t.data(),n*4);}else throw std::runtime_error("expected BF16/F16/F32 for "+t.name+", got "+t.dtype);return o;
}

static VulkanBuffer upload_bytes_chunked(const void* src,size_t bytes,const char* label){
    VulkanBuffer dst=vk.create_device_buffer(bytes);const size_t CHUNK=64ull<<20;VulkanBuffer st=vk.create_host_buffer(std::min(CHUNK,bytes));size_t off=0;while(off<bytes){size_t n=std::min((size_t)st.size,bytes-off);memcpy(st.mapped,(const uint8_t*)src+off,n);vk.upload_staging_buffer(dst,st,n,off);off+=n;if(bytes>CHUNK){fprintf(stderr,"\rUploading %-36s %5.1f%%",label,100.0*double(off)/double(bytes));fflush(stderr);}}if(bytes>CHUNK)fprintf(stderr,"\rUploading %-36s done        \n",label);vk.destroy_buffer(st);return dst;
}
static VulkanBuffer upload_f32_vec(const STensor& t){auto v=tensor_to_f32(t);return upload_bytes_chunked(v.data(),v.size()*4,t.name.c_str());}
static VulkanBuffer upload_bf16_matrix(const STensor& t){if(t.dtype!="BF16")throw std::runtime_error("dense matrix must be BF16: "+t.name+" dtype="+t.dtype);return upload_bytes_chunked(t.data(),t.nbytes(),t.name.c_str());}

static bool g_dense_q8=false;
struct Q8HostMatrix{std::vector<uint8_t> q;std::vector<float> scale;};
static Q8HostMatrix quantize_bf16_rows_q8(const STensor& t,const char* label){
    if(t.dtype!="BF16"||t.shape.size()!=2)throw std::runtime_error(std::string("Q8 dense matrix must be 2D BF16: ")+t.name);
    const int rows=(int)t.shape[0],cols=(int)t.shape[1];
    if((cols&3)!=0)throw std::runtime_error(std::string("Q8 dense cols must be divisible by 4: ")+t.name);
    const uint16_t* src=(const uint16_t*)t.data();Q8HostMatrix out;out.q.resize((size_t)rows*cols);out.scale.resize(rows);
    fprintf(stderr,"Quantizing %-35s",label);fflush(stderr);
    for(int r=0;r<rows;r++){
        const uint16_t* row=src+(size_t)r*cols;float ma=0.0f;
        for(int c=0;c<cols;c++)ma=std::max(ma,fabsf(bf16_to_f32(row[c])));
        float sc=ma>0.0f?ma/127.0f:1.0f;out.scale[r]=sc;float inv=1.0f/sc;uint8_t* dst=out.q.data()+(size_t)r*cols;
        for(int c=0;c<cols;c++){int v=(int)lrintf(bf16_to_f32(row[c])*inv);v=std::max(-127,std::min(127,v));dst[c]=(uint8_t)(int8_t)v;}
        if(rows>=8192&&((r+1)%8192==0||r+1==rows)){fprintf(stderr,"\rQuantizing %-35s %5.1f%%",label,100.0*double(r+1)/double(rows));fflush(stderr);}
    }
    fprintf(stderr,"\rQuantizing %-35s done        \n",label);return out;
}

// -----------------------------------------------------------------------------
// GPT-OSS shaders

static const char* g_bf16_embed = R"GLSL(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer W{uint w[];};
layout(push_constant) uniform PC{int token;int dim;int z0;int z1;}pc;
float bf(int i){uint z=w[i>>1];uint h=((i&1)==0)?(z&0xffffu):(z>>16);return uintBitsToFloat(h<<16);}
void main(){int i=int(gl_GlobalInvocationID.x);if(i<pc.dim)o[i]=bf(pc.token*pc.dim+i);}
)GLSL";

static const char* g_q8_embed = R"GLSL(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer W{uint w[];};
layout(set=0,binding=2) readonly buffer S{float sc[];};
layout(push_constant) uniform PC{int token;int dim;int z0;int z1;}pc;
int q8(int i){uint z=w[i>>2];uint b=(z>>uint((i&3)*8))&255u;int q=int(b);return q>=128?q-256:q;}
void main(){int i=int(gl_GlobalInvocationID.x);if(i<pc.dim)o[i]=float(q8(pc.token*pc.dim+i))*sc[pc.token];}
)GLSL";

static const char* g_rms = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer X{float x[];};
layout(set=0,binding=2) readonly buffer W{float w[];};
layout(push_constant) uniform PC{int n;float eps;int z0;int z1;}pc;
shared float partial[32];
void main(){
    int t=int(gl_LocalInvocationID.x);
    float q=0.0;
    for(int i=t;i<pc.n;i+=256)q+=x[i]*x[i];
    q=subgroupAdd(q);
    if(subgroupElect())partial[int(gl_SubgroupID)]=q;
    barrier();
    if(gl_SubgroupID==0){
        int lane=int(gl_SubgroupInvocationID);
        float v=lane<int(gl_NumSubgroups)?partial[lane]:0.0;
        v=subgroupAdd(v);
        if(subgroupElect())partial[0]=v;
    }
    barrier();
    float inv=inversesqrt(partial[0]/float(pc.n)+pc.eps);
    for(int i=t;i<pc.n;i+=256)o[i]=x[i]*inv*w[i];
}
)GLSL";

static const char* g_add = R"GLSL(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer X{float x[];};
layout(set=0,binding=1) readonly buffer Y{float y[];};
layout(push_constant) uniform PC{int n;float scale;int z0;int z1;}pc;
void main(){int i=int(gl_GlobalInvocationID.x);if(i<pc.n)x[i]+=pc.scale*y[i];}
)GLSL";

static const char* g_add_rms = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer X{float x[];};
layout(set=0,binding=1) readonly buffer Y{float y[];};
layout(set=0,binding=2) readonly buffer W{float w[];};
layout(set=0,binding=3) writeonly buffer O{float o[];};
layout(push_constant) uniform PC{int n;float eps;int z0;int z1;}pc;
shared float partial[32];

void main(){
    int t=int(gl_LocalInvocationID.x);
    float ss=0.0;
    for(int i=t;i<pc.n;i+=256){
        float v=x[i]+y[i];
        x[i]=v;
        ss+=v*v;
    }
    ss=subgroupAdd(ss);
    if(subgroupElect())partial[int(gl_SubgroupID)]=ss;
    barrier();

    if(gl_SubgroupID==0){
        int lane=int(gl_SubgroupInvocationID);
        float v=lane<int(gl_NumSubgroups)?partial[lane]:0.0;
        v=subgroupAdd(v);
        if(subgroupElect())partial[0]=v;
    }
    barrier();

    float inv=inversesqrt(partial[0]/float(pc.n)+pc.eps);
    for(int i=t;i<pc.n;i+=256)o[i]=x[i]*inv*w[i];
}
)GLSL";

static const char* g_bf16_matvec = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer X{float x[];};
layout(set=0,binding=2) readonly buffer W{uint w[];};
layout(set=0,binding=3) readonly buffer B{float bias[];};
layout(push_constant) uniform PC{int k;int n;int has_bias;int out_offset;}pc;
void main(){
    int row=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID);if(row>=pc.n)return;
    int lane=int(gl_SubgroupInvocationID),sg=int(gl_SubgroupSize);float v=0.0;int base=row*pc.k;
    // GPT-OSS dense K dimensions are even. One uint contains two adjacent BF16 values,
    // so consume both with a single weight load instead of reloading the uint twice.
    for(int c=lane*2;c+1<pc.k;c+=sg*2){uint z=w[(base+c)>>1];float w0=uintBitsToFloat((z&0xffffu)<<16);float w1=uintBitsToFloat((z>>16)<<16);v+=w0*x[c]+w1*x[c+1];}
    if((pc.k&1)!=0&&lane==0){int i=base+pc.k-1;uint z=w[i>>1];uint h=((i&1)==0)?(z&0xffffu):(z>>16);v+=uintBitsToFloat(h<<16)*x[pc.k-1];}
    v=subgroupAdd(v);if(subgroupElect())o[pc.out_offset+row]=v+(pc.has_bias!=0?bias[row]:0.0);
}
)GLSL";

static const char* g_q8_matvec = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer X{float x[];};
layout(set=0,binding=2) readonly buffer W{uint w[];};
layout(set=0,binding=3) readonly buffer S{float sc[];};
layout(set=0,binding=4) readonly buffer B{float bias[];};
layout(push_constant) uniform PC{int k;int n;int has_bias;int out_offset;}pc;
int sx(uint z,int sh){uint b=(z>>uint(sh))&255u;int q=int(b);return q>=128?q-256:q;}
void main(){
    int row=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID);if(row>=pc.n)return;
    int lane=int(gl_SubgroupInvocationID),sg=int(gl_SubgroupSize);float v=0.0;int base=row*pc.k;
    for(int c=lane*4;c+3<pc.k;c+=sg*4){uint z=w[(base+c)>>2];v+=float(sx(z,0))*x[c]+float(sx(z,8))*x[c+1]+float(sx(z,16))*x[c+2]+float(sx(z,24))*x[c+3];}
    v=subgroupAdd(v)*sc[row];if(subgroupElect())o[pc.out_offset+row]=v+(pc.has_bias!=0?bias[row]:0.0);
}
)GLSL";

static const char* g_qkv_rope_cache = R"GLSL(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer QKV{float a[];};
layout(set=0,binding=1) writeonly buffer Q{float q[];};
layout(set=0,binding=2) buffer KC{float kc[];};
layout(set=0,binding=3) buffer VC{float vc[];};
layout(set=0,binding=4) readonly buffer C{float co[];};
layout(set=0,binding=5) readonly buffer S{float si[];};
layout(push_constant) uniform PC{int pos;int ctx;int layer;int qheads;int kvheads;int hd;int rot_pairs;int pad;}pc;

void main(){
    int i=int(gl_GlobalInvocationID.x);
    int q_pairs=pc.qheads*pc.rot_pairs;
    int k_pairs=pc.kvheads*pc.rot_pairs;
    int v_count=pc.kvheads*pc.hd;
    int kvdim=pc.kvheads*pc.hd;
    int cache0=(pc.layer*pc.ctx+pc.pos)*kvdim;

    if(i<q_pairs){
        int h=i/pc.rot_pairs;
        int d=i-h*pc.rot_pairs;
        int src=h*pc.hd;
        float x=a[src+d], y=a[src+d+pc.rot_pairs];
        float c=co[pc.pos*pc.rot_pairs+d], s=si[pc.pos*pc.rot_pairs+d];
        q[src+d]=x*c-y*s;
        q[src+d+pc.rot_pairs]=y*c+x*s;
        return;
    }
    i-=q_pairs;

    if(i<k_pairs){
        int h=i/pc.rot_pairs;
        int d=i-h*pc.rot_pairs;
        int src=pc.qheads*pc.hd+h*pc.hd;
        int dst=cache0+h*pc.hd;
        float x=a[src+d], y=a[src+d+pc.rot_pairs];
        float c=co[pc.pos*pc.rot_pairs+d], s=si[pc.pos*pc.rot_pairs+d];
        kc[dst+d]=x*c-y*s;
        kc[dst+d+pc.rot_pairs]=y*c+x*s;
        return;
    }
    i-=k_pairs;

    if(i<v_count){
        int src=pc.qheads*pc.hd+pc.kvheads*pc.hd+i;
        vc[cache0+i]=a[src];
    }
}
)GLSL";

static const char* g_split_qkv = R"GLSL(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer QKV{float a[];};
layout(set=0,binding=1) writeonly buffer Q{float q[];};
layout(set=0,binding=2) writeonly buffer K{float k[];};
layout(set=0,binding=3) writeonly buffer V{float v[];};
layout(push_constant) uniform PC{int qn;int kn;int vn;int z;}pc;
void main(){int i=int(gl_GlobalInvocationID.x);if(i<pc.qn)q[i]=a[i];else if(i<pc.qn+pc.kn)k[i-pc.qn]=a[i];else if(i<pc.qn+pc.kn+pc.vn)v[i-pc.qn-pc.kn]=a[i];}
)GLSL";

static const char* g_rope_q = R"GLSL(
#version 450
layout(local_size_x=32) in;
layout(set=0,binding=0) buffer Q{float q[];};
layout(set=0,binding=1) readonly buffer C{float co[];};
layout(set=0,binding=2) readonly buffer S{float si[];};
layout(push_constant) uniform PC{int pos;int heads;int hd;int rot_pairs;}pc;
void main(){int h=int(gl_WorkGroupID.x),d=int(gl_LocalInvocationID.x);if(h>=pc.heads||d>=pc.rot_pairs)return;int b=h*pc.hd;float x=q[b+d],y=q[b+d+pc.rot_pairs];float c=co[pc.pos*pc.rot_pairs+d],s=si[pc.pos*pc.rot_pairs+d];q[b+d]=x*c-y*s;q[b+d+pc.rot_pairs]=y*c+x*s;}
)GLSL";

static const char* g_rope_k_store = R"GLSL(
#version 450
layout(local_size_x=32) in;
layout(set=0,binding=0) readonly buffer K{float k[];};
layout(set=0,binding=1) buffer KC{float cache[];};
layout(set=0,binding=2) readonly buffer C{float co[];};
layout(set=0,binding=3) readonly buffer S{float si[];};
layout(push_constant) uniform PC{int pos;int ctx;int layer;int heads;int hd;int rot_pairs;}pc;
void main(){int h=int(gl_WorkGroupID.x),d=int(gl_LocalInvocationID.x);if(h>=pc.heads||d>=pc.rot_pairs)return;int src=h*pc.hd;int dst=(pc.layer*pc.ctx+pc.pos)*pc.heads*pc.hd+h*pc.hd;float x=k[src+d],y=k[src+d+pc.rot_pairs];float c=co[pc.pos*pc.rot_pairs+d],s=si[pc.pos*pc.rot_pairs+d];cache[dst+d]=x*c-y*s;cache[dst+d+pc.rot_pairs]=y*c+x*s;}
)GLSL";

static const char* g_v_store = R"GLSL(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer V{float v[];};
layout(set=0,binding=1) buffer VC{float cache[];};
layout(push_constant) uniform PC{int pos;int ctx;int layer;int count;}pc;
void main(){int i=int(gl_GlobalInvocationID.x);if(i<pc.count)cache[(pc.layer*pc.ctx+pc.pos)*pc.count+i]=v[i];}
)GLSL";

static const char* g_attention = R"GLSL(
#version 450
layout(local_size_x=32) in;
layout(set=0,binding=0) readonly buffer Q{float q[];};
layout(set=0,binding=1) readonly buffer KC{float kc[];};
layout(set=0,binding=2) readonly buffer VC{float vc[];};
layout(set=0,binding=3) readonly buffer SN{float sinks[];};
layout(set=0,binding=4) writeonly buffer O{float o[];};
layout(push_constant) uniform PC{int pos;int ctx;int layer;int qheads;int kvheads;int hd;int sliding;float scale;}pc;

/*
 * One-pass online softmax.
 *
 * The old kernel loaded K and recomputed Q.K three times: max pass, denominator
 * pass, and value pass.  Each lane now owns a strided set of positions and keeps
 * a numerically-stable (max, denominator, weighted-V) state.  The 32 lane states
 * are merged with the exact online-softmax merge rule.
 */
shared float lane_m[32];
shared float lane_d[32];
shared float acc[32][64];

void main(){
    int tid=int(gl_LocalInvocationID.x);
    int h=int(gl_WorkGroupID.x);
    if(h>=pc.qheads)return;

    int kvh=h*pc.kvheads/pc.qheads;
    int kvdim=pc.kvheads*pc.hd;
    int qoff=h*pc.hd;
    int start=(pc.sliding>0)?max(0,pc.pos-pc.sliding+1):0;
    int layer0=pc.layer*pc.ctx*kvdim;

    float m=-3.402823e38;
    float dsum=0.0;
    for(int j=0;j<pc.hd;j++)acc[tid][j]=0.0;

    for(int p=start+tid;p<=pc.pos;p+=32){
        int ko=layer0+p*kvdim+kvh*pc.hd;
        float score=0.0;
        for(int j=0;j<pc.hd;j++)score+=q[qoff+j]*kc[ko+j];
        score*=pc.scale;

        int vo=layer0+p*kvdim+kvh*pc.hd;
        if(dsum==0.0){
            m=score;
            dsum=1.0;
            for(int j=0;j<pc.hd;j++)acc[tid][j]=vc[vo+j];
        }else if(score<=m){
            float w=exp(score-m);
            dsum+=w;
            for(int j=0;j<pc.hd;j++)acc[tid][j]+=w*vc[vo+j];
        }else{
            float old_scale=exp(m-score);
            dsum=dsum*old_scale+1.0;
            for(int j=0;j<pc.hd;j++)acc[tid][j]=acc[tid][j]*old_scale+vc[vo+j];
            m=score;
        }
    }

    lane_m[tid]=m;
    lane_d[tid]=dsum;
    barrier();

    for(int s=16;s>0;s>>=1){
        if(tid<s){
            float ma=lane_m[tid], mb=lane_m[tid+s];
            float da=lane_d[tid], db=lane_d[tid+s];
            if(db!=0.0){
                float nm=max(ma,mb);
                float sa=(da==0.0)?0.0:exp(ma-nm);
                float sb=exp(mb-nm);
                for(int j=0;j<pc.hd;j++)
                    acc[tid][j]=acc[tid][j]*sa+acc[tid+s][j]*sb;
                lane_d[tid]=da*sa+db*sb;
                lane_m[tid]=nm;
            }
        }
        barrier();
    }

    if(tid==0){
        // Attention sink contributes probability mass with a zero value vector.
        float m0=lane_m[0], d0=lane_d[0], sink=sinks[h];
        float nm=max(m0,sink);
        float sa=(d0==0.0)?0.0:exp(m0-nm);
        float sd=exp(sink-nm);
        float den=d0*sa+sd;
        float inv=1.0/den;
        for(int j=0;j<pc.hd;j++)o[qoff+j]=acc[0][j]*sa*inv;
    }
}
)GLSL";

static const char* g_add_rms_router_bf16 = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer X{float x[];};
layout(set=0,binding=1) readonly buffer Y{float y[];};
layout(set=0,binding=2) readonly buffer NW{float nw[];};
layout(set=0,binding=3) buffer N{float norm[];};
layout(set=0,binding=4) readonly buffer W{uint w[];};
layout(set=0,binding=5) readonly buffer B{float bias[];};
layout(set=0,binding=6) writeonly buffer IDs{int ids[];};
layout(set=0,binding=7) writeonly buffer RW{float rw[];};
layout(push_constant) uniform PC{int n;int experts;int topk;float eps;}pc;
shared float partial[32];
shared float logits[128];

void main(){
    int t=int(gl_LocalInvocationID.x);
    float ss=0.0;
    for(int i=t;i<pc.n;i+=256){
        float v=x[i]+y[i];
        x[i]=v;
        ss+=v*v;
    }
    ss=subgroupAdd(ss);
    if(subgroupElect())partial[int(gl_SubgroupID)]=ss;
    barrier();
    if(gl_SubgroupID==0){
        int lane=int(gl_SubgroupInvocationID);
        float v=lane<int(gl_NumSubgroups)?partial[lane]:0.0;
        v=subgroupAdd(v);
        if(subgroupElect())partial[0]=v;
    }
    barrier();
    float inv=inversesqrt(partial[0]/float(pc.n)+pc.eps);
    for(int i=t;i<pc.n;i+=256)norm[i]=x[i]*inv*nw[i];
    memoryBarrierBuffer();
    barrier();

    int lane=int(gl_SubgroupInvocationID);
    int sgid=int(gl_SubgroupID);
    int nsg=int(gl_NumSubgroups);
    for(int row=sgid;row<pc.experts;row+=nsg){
        float v=0.0;
        int base=row*pc.n;
        for(int c=lane*2;c+1<pc.n;c+=int(gl_SubgroupSize)*2){
            uint z=w[(base+c)>>1];
            float w0=uintBitsToFloat((z&0xffffu)<<16);
            float w1=uintBitsToFloat((z>>16)<<16);
            v+=w0*norm[c]+w1*norm[c+1];
        }
        v=subgroupAdd(v);
        if(subgroupElect())logits[row]=v+bias[row];
    }
    barrier();
    if(t==0){
        bool used[128];
        for(int i=0;i<pc.experts;i++)used[i]=false;
        float vals[8];float mx=-3.402823e38;
        for(int s=0;s<pc.topk;s++){
            float best=-3.402823e38;int bi=0;
            for(int i=0;i<pc.experts;i++)if(!used[i]&&logits[i]>best){best=logits[i];bi=i;}
            used[bi]=true;ids[s]=bi;vals[s]=best;mx=max(mx,best);
        }
        float sum=0.0;
        for(int s=0;s<pc.topk;s++)sum+=exp(vals[s]-mx);
        for(int s=0;s<pc.topk;s++)rw[s]=exp(vals[s]-mx)/sum;
    }
}
)GLSL";

static const char* g_add_rms_router_q8 = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer X{float x[];};
layout(set=0,binding=1) readonly buffer Y{float y[];};
layout(set=0,binding=2) readonly buffer NW{float nw[];};
layout(set=0,binding=3) buffer N{float norm[];};
layout(set=0,binding=4) readonly buffer W{uint w[];};
layout(set=0,binding=5) readonly buffer S{float sc[];};
layout(set=0,binding=6) readonly buffer B{float bias[];};
layout(set=0,binding=7) writeonly buffer IDs{int ids[];};
layout(set=0,binding=8) writeonly buffer RW{float rw[];};
layout(push_constant) uniform PC{int n;int experts;int topk;float eps;}pc;
shared float partial[32];
shared float logits[128];
int sx(uint z,int sh){uint b=(z>>uint(sh))&255u;int q=int(b);return q>=128?q-256:q;}

void main(){
    int t=int(gl_LocalInvocationID.x);
    float ss=0.0;
    for(int i=t;i<pc.n;i+=256){
        float v=x[i]+y[i];
        x[i]=v;
        ss+=v*v;
    }
    ss=subgroupAdd(ss);
    if(subgroupElect())partial[int(gl_SubgroupID)]=ss;
    barrier();
    if(gl_SubgroupID==0){
        int lane=int(gl_SubgroupInvocationID);
        float v=lane<int(gl_NumSubgroups)?partial[lane]:0.0;
        v=subgroupAdd(v);
        if(subgroupElect())partial[0]=v;
    }
    barrier();
    float inv=inversesqrt(partial[0]/float(pc.n)+pc.eps);
    for(int i=t;i<pc.n;i+=256)norm[i]=x[i]*inv*nw[i];
    memoryBarrierBuffer();
    barrier();

    int lane=int(gl_SubgroupInvocationID);
    int sgid=int(gl_SubgroupID);
    int nsg=int(gl_NumSubgroups);
    for(int row=sgid;row<pc.experts;row+=nsg){
        float v=0.0;
        int base=row*pc.n;
        for(int c=lane*4;c+3<pc.n;c+=int(gl_SubgroupSize)*4){
            uint z=w[(base+c)>>2];
            v+=float(sx(z,0))*norm[c]+float(sx(z,8))*norm[c+1]+
               float(sx(z,16))*norm[c+2]+float(sx(z,24))*norm[c+3];
        }
        v=subgroupAdd(v)*sc[row];
        if(subgroupElect())logits[row]=v+bias[row];
    }
    barrier();
    if(t==0){
        bool used[128];
        for(int i=0;i<pc.experts;i++)used[i]=false;
        float vals[8];float mx=-3.402823e38;
        for(int s=0;s<pc.topk;s++){
            float best=-3.402823e38;int bi=0;
            for(int i=0;i<pc.experts;i++)if(!used[i]&&logits[i]>best){best=logits[i];bi=i;}
            used[bi]=true;ids[s]=bi;vals[s]=best;mx=max(mx,best);
        }
        float sum=0.0;
        for(int s=0;s<pc.topk;s++)sum+=exp(vals[s]-mx);
        for(int s=0;s<pc.topk;s++)rw[s]=exp(vals[s]-mx)/sum;
    }
}
)GLSL";

static const char* g_router_bf16 = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer X{float x[];};
layout(set=0,binding=1) readonly buffer W{uint w[];};
layout(set=0,binding=2) readonly buffer B{float bias[];};
layout(set=0,binding=3) writeonly buffer IDs{int ids[];};
layout(set=0,binding=4) writeonly buffer RW{float rw[];};
layout(push_constant) uniform PC{int k;int experts;int topk;int pad;}pc;
shared float logits[128];

void main(){
    int lane=int(gl_SubgroupInvocationID);
    int sgid=int(gl_SubgroupID);
    int nsg=int(gl_NumSubgroups);

    for(int row=sgid;row<pc.experts;row+=nsg){
        float v=0.0;
        int base=row*pc.k;
        for(int c=lane*2;c+1<pc.k;c+=int(gl_SubgroupSize)*2){
            uint z=w[(base+c)>>1];
            float w0=uintBitsToFloat((z&0xffffu)<<16);
            float w1=uintBitsToFloat((z>>16)<<16);
            v+=w0*x[c]+w1*x[c+1];
        }
        v=subgroupAdd(v);
        if(subgroupElect())logits[row]=v+bias[row];
    }
    barrier();

    if(gl_LocalInvocationID.x==0){
        bool used[128];
        for(int i=0;i<pc.experts;i++)used[i]=false;
        float vals[8];
        float mx=-3.402823e38;
        for(int s=0;s<pc.topk;s++){
            float best=-3.402823e38;int bi=0;
            for(int i=0;i<pc.experts;i++)if(!used[i]&&logits[i]>best){best=logits[i];bi=i;}
            used[bi]=true;ids[s]=bi;vals[s]=best;mx=max(mx,best);
        }
        float sum=0.0;
        for(int s=0;s<pc.topk;s++)sum+=exp(vals[s]-mx);
        for(int s=0;s<pc.topk;s++)rw[s]=exp(vals[s]-mx)/sum;
    }
}
)GLSL";

static const char* g_router_q8 = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer X{float x[];};
layout(set=0,binding=1) readonly buffer W{uint w[];};
layout(set=0,binding=2) readonly buffer S{float sc[];};
layout(set=0,binding=3) readonly buffer B{float bias[];};
layout(set=0,binding=4) writeonly buffer IDs{int ids[];};
layout(set=0,binding=5) writeonly buffer RW{float rw[];};
layout(push_constant) uniform PC{int k;int experts;int topk;int pad;}pc;
shared float logits[128];

int sx(uint z,int sh){
    uint b=(z>>uint(sh))&255u;
    int q=int(b);
    return q>=128?q-256:q;
}
void main(){
    int lane=int(gl_SubgroupInvocationID);
    int sgid=int(gl_SubgroupID);
    int nsg=int(gl_NumSubgroups);

    for(int row=sgid;row<pc.experts;row+=nsg){
        float v=0.0;
        int base=row*pc.k;
        for(int c=lane*4;c+3<pc.k;c+=int(gl_SubgroupSize)*4){
            uint z=w[(base+c)>>2];
            v+=float(sx(z,0))*x[c]+float(sx(z,8))*x[c+1]+
               float(sx(z,16))*x[c+2]+float(sx(z,24))*x[c+3];
        }
        v=subgroupAdd(v)*sc[row];
        if(subgroupElect())logits[row]=v+bias[row];
    }
    barrier();

    if(gl_LocalInvocationID.x==0){
        bool used[128];
        for(int i=0;i<pc.experts;i++)used[i]=false;
        float vals[8];
        float mx=-3.402823e38;
        for(int s=0;s<pc.topk;s++){
            float best=-3.402823e38;int bi=0;
            for(int i=0;i<pc.experts;i++)if(!used[i]&&logits[i]>best){best=logits[i];bi=i;}
            used[bi]=true;ids[s]=bi;vals[s]=best;mx=max(mx,best);
        }
        float sum=0.0;
        for(int s=0;s<pc.topk;s++)sum+=exp(vals[s]-mx);
        for(int s=0;s<pc.topk;s++)rw[s]=exp(vals[s]-mx)/sum;
    }
}
)GLSL";

static const char* g_topk = R"GLSL(
#version 450
layout(local_size_x=1) in;
layout(set=0,binding=0) readonly buffer L{float l[];};
layout(set=0,binding=1) writeonly buffer IDs{int ids[];};
layout(set=0,binding=2) writeonly buffer W{float w[];};
layout(push_constant) uniform PC{int experts;int k;int z0;int z1;}pc;
void main(){bool used[128];for(int i=0;i<pc.experts;i++)used[i]=false;float vals[8];float mx=-3.402823e38;for(int s=0;s<pc.k;s++){float best=-3.402823e38;int bi=0;for(int i=0;i<pc.experts;i++)if(!used[i]&&l[i]>best){best=l[i];bi=i;}used[bi]=true;ids[s]=bi;vals[s]=best;mx=max(mx,best);}float sum=0.0;for(int s=0;s<pc.k;s++)sum+=exp(vals[s]-mx);for(int s=0;s<pc.k;s++)w[s]=exp(vals[s]-mx)/sum;}
)GLSL";

static const char* g_mxfp4_expert = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer X{float x[];};
layout(set=0,binding=2) readonly buffer BL{uint blocks[];};
layout(set=0,binding=3) readonly buffer SC{uint scales[];};
layout(set=0,binding=4) readonly buffer BI{uint bias[];};
layout(set=0,binding=5) readonly buffer SM{int slot_map[];};
layout(push_constant) uniform PC{int rows;int cols;int groups;int slots;int input_stride;int output_stride;}pc;
uint byte_at_blocks(int i){uint z=blocks[i>>2];return (z>>uint((i&3)*8))&255u;}
uint byte_at_scales(int i){uint z=scales[i>>2];return (z>>uint((i&3)*8))&255u;}
float bf_bias(int i){uint z=bias[i>>1];uint h=((i&1)==0)?(z&0xffffu):(z>>16);return uintBitsToFloat(h<<16);}
float fp4(uint q){const float lut[16]=float[](0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,-0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0);return lut[q&15u];}
float e8m0_scale(uint sb){if(sb==0u)return uintBitsToFloat(0x00400000u);return uintBitsToFloat(sb<<23);}
void main(){
    int route_slot=int(gl_WorkGroupID.y);if(route_slot>=pc.slots)return;
    int cache_slot=slot_map[route_slot];
    int row=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID);if(row>=pc.rows)return;

    int lane=int(gl_SubgroupInvocationID);
    int segment=lane>>4;          // 16 lanes decode one 32-value MXFP4 group
    int sublane=lane&15;
    int segments=int(gl_SubgroupSize)>>4;
    float sum=0.0;

    // A wave32 handles two MXFP4 groups at once; a wave64 handles four.
    // The old kernel used only lanes 0..15 for every group.
    for(int g0=0;g0<pc.groups;g0+=segments){
        int g=g0+segment;
        if(g<pc.groups){
            int si=(cache_slot*pc.rows+row)*pc.groups+g;
            float scale=(sublane==0)?e8m0_scale(byte_at_scales(si)):0.0;
            scale=subgroupBroadcast(scale,uint(segment<<4));
            int bo=((cache_slot*pc.rows+row)*pc.groups+g)*16+sublane;
            uint b=byte_at_blocks(bo);
            int xi=route_slot*pc.input_stride+g*32+sublane*2;
            sum+=(fp4(b&15u)*x[xi]+fp4(b>>4)*x[xi+1])*scale;
        }
    }
    sum=subgroupAdd(sum);
    if(subgroupElect())o[route_slot*pc.output_stride+row]=sum+bf_bias(cache_slot*pc.rows+row);
}
)GLSL";

static const char* g_mxfp4_expert_swiglu = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer X{float x[];};
layout(set=0,binding=2) readonly buffer BL{uint blocks[];};
layout(set=0,binding=3) readonly buffer SC{uint scales[];};
layout(set=0,binding=4) readonly buffer BI{uint bias[];};
layout(set=0,binding=5) readonly buffer SM{int slot_map[];};
layout(push_constant) uniform PC{
    int rows;int cols;int groups;int slots;int input_stride;int output_stride;
    float limit;float alpha;
}pc;
shared float rowv[8];

uint byte_at_blocks(int i){uint z=blocks[i>>2];return (z>>uint((i&3)*8))&255u;}
uint byte_at_scales(int i){uint z=scales[i>>2];return (z>>uint((i&3)*8))&255u;}
float bf_bias(int i){uint z=bias[i>>1];uint h=((i&1)==0)?(z&0xffffu):(z>>16);return uintBitsToFloat(h<<16);}
float fp4(uint q){const float lut[16]=float[](0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,-0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0);return lut[q&15u];}
float e8m0_scale(uint sb){if(sb==0u)return uintBitsToFloat(0x00400000u);return uintBitsToFloat(sb<<23);}

void main(){
    int route_slot=int(gl_WorkGroupID.y);
    if(route_slot>=pc.slots)return;
    int cache_slot=slot_map[route_slot];
    int sgid=int(gl_SubgroupID);
    int row=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+sgid;
    if(row>=pc.rows)return;

    int lane=int(gl_SubgroupInvocationID);
    int segment=lane>>4;
    int sublane=lane&15;
    int segments=int(gl_SubgroupSize)>>4;
    float sum=0.0;

    for(int g0=0;g0<pc.groups;g0+=segments){
        int g=g0+segment;
        if(g<pc.groups){
            int si=(cache_slot*pc.rows+row)*pc.groups+g;
            float scale=(sublane==0)?e8m0_scale(byte_at_scales(si)):0.0;
            scale=subgroupBroadcast(scale,uint(segment<<4));
            int bo=((cache_slot*pc.rows+row)*pc.groups+g)*16+sublane;
            uint b=byte_at_blocks(bo);
            int xi=route_slot*pc.input_stride+g*32+sublane*2;
            sum+=(fp4(b&15u)*x[xi]+fp4(b>>4)*x[xi+1])*scale;
        }
    }
    sum=subgroupAdd(sum);
    if(subgroupElect())rowv[sgid]=sum+bf_bias(cache_slot*pc.rows+row);
    barrier();

    if(subgroupElect() && (sgid&1)==0){
        int j=row>>1;
        float gate=min(rowv[sgid],pc.limit);
        float lin=clamp(rowv[sgid+1],-pc.limit,pc.limit);
        float silu=gate/(1.0+exp(-pc.alpha*gate));
        o[route_slot*pc.output_stride+j]=silu*(lin+1.0);
    }
}
)GLSL";

static const char* g_mxfp4_expert_reduce = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer X{float x[];};
layout(set=0,binding=2) readonly buffer BL{uint blocks[];};
layout(set=0,binding=3) readonly buffer SC{uint scales[];};
layout(set=0,binding=4) readonly buffer BI{uint bias[];};
layout(set=0,binding=5) readonly buffer SM{int slot_map[];};
layout(set=0,binding=6) readonly buffer RW{float route_w[];};
layout(push_constant) uniform PC{int rows;int cols;int groups;int slots;int input_stride;int output_stride;}pc;
shared float part[8];

uint byte_at_blocks(int i){uint z=blocks[i>>2];return (z>>uint((i&3)*8))&255u;}
uint byte_at_scales(int i){uint z=scales[i>>2];return (z>>uint((i&3)*8))&255u;}
float bf_bias(int i){uint z=bias[i>>1];uint h=((i&1)==0)?(z&0xffffu):(z>>16);return uintBitsToFloat(h<<16);}
float fp4(uint q){const float lut[16]=float[](0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,-0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0);return lut[q&15u];}
float e8m0_scale(uint sb){if(sb==0u)return uintBitsToFloat(0x00400000u);return uintBitsToFloat(sb<<23);}

void main(){
    int nsg=int(gl_NumSubgroups);
    int rows_per_wg=nsg/pc.slots;
    if(rows_per_wg<1)return;

    int sgid=int(gl_SubgroupID);
    int row_in_wg=sgid/pc.slots;
    int route_slot=sgid-row_in_wg*pc.slots;
    int row=int(gl_WorkGroupID.x)*rows_per_wg+row_in_wg;
    if(row>=pc.rows)return;

    int cache_slot=slot_map[route_slot];
    int lane=int(gl_SubgroupInvocationID);
    int segment=lane>>4;
    int sublane=lane&15;
    int segments=int(gl_SubgroupSize)>>4;
    float sum=0.0;

    for(int g0=0;g0<pc.groups;g0+=segments){
        int g=g0+segment;
        if(g<pc.groups){
            int si=(cache_slot*pc.rows+row)*pc.groups+g;
            float scale=(sublane==0)?e8m0_scale(byte_at_scales(si)):0.0;
            scale=subgroupBroadcast(scale,uint(segment<<4));
            int bo=((cache_slot*pc.rows+row)*pc.groups+g)*16+sublane;
            uint b=byte_at_blocks(bo);
            int xi=route_slot*pc.input_stride+g*32+sublane*2;
            sum+=(fp4(b&15u)*x[xi]+fp4(b>>4)*x[xi+1])*scale;
        }
    }
    sum=subgroupAdd(sum);
    if(subgroupElect())
        part[sgid]=(sum+bf_bias(cache_slot*pc.rows+row))*route_w[route_slot];
    barrier();

    if(subgroupElect() && route_slot==0){
        float v=0.0;
        int base=row_in_wg*pc.slots;
        for(int s=0;s<pc.slots;s++)v+=part[base+s];
        o[row]=v;
    }
}
)GLSL";

static const char* g_swiglu = R"GLSL(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer I{float a[];};
layout(set=0,binding=1) writeonly buffer O{float o[];};
layout(push_constant) uniform PC{int n;int slots;float limit;float alpha;}pc;
void main(){int j=int(gl_GlobalInvocationID.x),s=int(gl_WorkGroupID.y);if(j>=pc.n||s>=pc.slots)return;int b=s*(pc.n*2);float g=min(a[b+2*j],pc.limit);float lin=clamp(a[b+2*j+1],-pc.limit,pc.limit);float silu=g/(1.0+exp(-pc.alpha*g));o[s*pc.n+j]=silu*(lin+1.0);}
)GLSL";

static const char* g_reduce_moe = R"GLSL(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer A{float a[];};
layout(set=0,binding=1) readonly buffer W{float w[];};
layout(set=0,binding=2) writeonly buffer O{float o[];};
layout(push_constant) uniform PC{int n;int slots;int z0;int z1;}pc;
void main(){int i=int(gl_GlobalInvocationID.x);if(i>=pc.n)return;float v=0.0;for(int s=0;s<pc.slots;s++)v+=a[s*pc.n+i]*w[s];o[i]=v;}
)GLSL";

// Exact categorical sampling via the Gumbel-max trick.
// This avoids materializing a 201k-element softmax and removes the old one-thread
// O(vocab) multinomial scan.
static const char* g_gumbel_sample = R"GLSL(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer L{float l[];};
layout(set=0,binding=1) writeonly buffer O{int o[];};
layout(push_constant) uniform PC{int n;float inv_temperature;uint seed;uint pad;}pc;
shared float sv[256];
shared int si[256];

uint hash32(uint x){
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
float uniform_open(uint i){
    uint h=hash32(i ^ pc.seed)>>8;
    return (float(h)+0.5) * 5.9604644775390625e-8;
}
void main(){
    int t=int(gl_LocalInvocationID.x);
    float best=-3.402823e38;
    int bi=0;
    for(int i=t;i<pc.n;i+=256){
        float u=uniform_open(uint(i));
        float g=-log(-log(u));
        float score=l[i]*pc.inv_temperature+g;
        if(score>best){best=score;bi=i;}
    }
    sv[t]=best;si[t]=bi;barrier();
    for(int d=128;d>0;d>>=1){
        if(t<d&&sv[t+d]>sv[t]){sv[t]=sv[t+d];si[t]=si[t+d];}
        barrier();
    }
    if(t==0)o[0]=si[0];
}
)GLSL";
static const char* g_argmax = R"GLSL(
#version 450
layout(local_size_x=256) in;layout(set=0,binding=0) readonly buffer L{float l[];};layout(set=0,binding=1) writeonly buffer O{int o[];};layout(push_constant) uniform PC{int n;}pc;shared float sv[256];shared int si[256];
void main(){int t=int(gl_LocalInvocationID.x);float b=-3.402823e38;int bi=0;for(int i=t;i<pc.n;i+=256)if(l[i]>b){b=l[i];bi=i;}sv[t]=b;si[t]=bi;barrier();for(int d=128;d>0;d>>=1){if(t<d&&sv[t+d]>sv[t]){sv[t]=sv[t+d];si[t]=si[t+d];}barrier();}if(t==0)o[0]=si[0];}
)GLSL";

// -----------------------------------------------------------------------------
// Model and staged MXFP4 experts

struct GptConfig {
    int layers=0,experts=0,topk=4,vocab=201088,hidden=2880,intermediate=2880;
    int head_dim=64,q_heads=64,kv_heads=8,sliding=128,max_ctx=131072,initial_ctx=4096;
    float rope_theta=150000.0f,rope_factor=32.0f,ntk_alpha=1.0f,ntk_beta=32.0f,swiglu_limit=7.0f;
};
static GptConfig load_config(const fs::path& p){
    JValue j=read_json(p);GptConfig c;
    auto gi=[&](const char* k,int d){auto x=j.find(k);return x?x->as_int():d;};
    auto gf=[&](const char* k,float d){auto x=j.find(k);return x?(float)x->as_num():d;};
    c.layers=gi("num_hidden_layers",24);
    c.experts=gi("num_experts",gi("num_local_experts",32));
    c.topk=gi("experts_per_token",gi("num_experts_per_tok",4));
    c.vocab=gi("vocab_size",201088);c.hidden=gi("hidden_size",2880);c.intermediate=gi("intermediate_size",2880);
    c.head_dim=gi("head_dim",64);c.q_heads=gi("num_attention_heads",64);c.kv_heads=gi("num_key_value_heads",8);
    c.sliding=gi("sliding_window",128);c.max_ctx=gi("max_position_embeddings",131072);
    c.initial_ctx=gi("initial_context_length",4096);c.rope_theta=gf("rope_theta",150000.f);
    c.rope_factor=gf("rope_scaling_factor",32.f);c.ntk_alpha=gf("rope_ntk_alpha",1.f);c.ntk_beta=gf("rope_ntk_beta",32.f);
    c.swiglu_limit=gf("swiglu_limit",7.f);
    if(const JValue* r=j.find("rope_scaling")){if(r->type==JValue::OBJECT){
        if(const JValue* x=r->find("factor"))c.rope_factor=(float)x->as_num();
        if(const JValue* x=r->find("original_max_position_embeddings"))c.initial_ctx=x->as_int();
        if(const JValue* x=r->find("beta_slow"))c.ntk_alpha=(float)x->as_num();
        if(const JValue* x=r->find("beta_fast"))c.ntk_beta=(float)x->as_num();
    }}
    return c;
}

struct DMat{VulkanBuffer b,scale;int rows=0,cols=0;bool q8=false;};
static DMat upload_mat(const STensor& t){if(t.shape.size()!=2)throw std::runtime_error("expected 2D matrix: "+t.name);DMat m;m.rows=(int)t.shape[0];m.cols=(int)t.shape[1];m.q8=g_dense_q8;if(m.q8){auto q=quantize_bf16_rows_q8(t,t.name.c_str());m.b=upload_bytes_chunked(q.q.data(),q.q.size(),t.name.c_str());m.scale=upload_bytes_chunked(q.scale.data(),q.scale.size()*4,(t.name+".q8_scale").c_str());}else m.b=upload_bf16_matrix(t);return m;}

struct ExpertView{
    const STensor *blocks=nullptr,*scales=nullptr,*bias=nullptr;int experts=0,rows=0,groups=0,cols=0;size_t block_slice=0,scale_slice=0,bias_slice=0;
};
static ExpertView expert_view_named(const SafeTensorSet& st,const std::string& blocks,const std::string& scales,const std::string& bias){
    ExpertView e;e.blocks=&st.get(blocks);e.scales=&st.get(scales);e.bias=&st.get(bias);
    if(e.blocks->shape.size()!=4||e.scales->shape.size()!=3||e.bias->shape.size()!=2)throw std::runtime_error("unexpected MXFP4 tensor rank: "+blocks);
    e.experts=(int)e.blocks->shape[0];e.rows=(int)e.blocks->shape[1];e.groups=(int)e.blocks->shape[2];
    if(e.blocks->shape[3]!=16)throw std::runtime_error("MXFP4 blocks must pack 16 bytes");e.cols=e.groups*32;
    if(e.scales->shape[0]!=e.experts||e.scales->shape[1]!=e.rows||e.scales->shape[2]!=e.groups)throw std::runtime_error("MXFP4 scale shape mismatch");
    if(e.bias->shape[0]!=e.experts||e.bias->shape[1]!=e.rows||e.bias->dtype!="BF16")throw std::runtime_error("expert bias shape/dtype mismatch");
    e.block_slice=e.blocks->nbytes()/e.experts;e.scale_slice=e.scales->nbytes()/e.experts;e.bias_slice=e.bias->nbytes()/e.experts;return e;
}
static ExpertView expert_view_original(const SafeTensorSet& st,const std::string& base){
    std::string bias=base;size_t q=bias.rfind("_weight");if(q==std::string::npos)throw std::runtime_error("bad expert weight name");bias.replace(q,7,"_bias");
    return expert_view_named(st,base+".blocks",base+".scales",bias);
}
static DMat upload_concat_bf16_rows(const STensor& a,const STensor& b,const STensor& c,const char* label){
    if(a.dtype!="BF16"||b.dtype!="BF16"||c.dtype!="BF16"||a.shape.size()!=2||b.shape.size()!=2||c.shape.size()!=2||a.shape[1]!=b.shape[1]||a.shape[1]!=c.shape[1])throw std::runtime_error(std::string("bad BF16 concat for ")+label);
    DMat m;m.rows=(int)(a.shape[0]+b.shape[0]+c.shape[0]);m.cols=(int)a.shape[1];m.q8=g_dense_q8;
    if(!m.q8){size_t total=a.nbytes()+b.nbytes()+c.nbytes();std::vector<uint8_t> tmp(total);size_t off=0;memcpy(tmp.data()+off,a.data(),a.nbytes());off+=a.nbytes();memcpy(tmp.data()+off,b.data(),b.nbytes());off+=b.nbytes();memcpy(tmp.data()+off,c.data(),c.nbytes());m.b=upload_bytes_chunked(tmp.data(),tmp.size(),label);return m;}
    auto qa=quantize_bf16_rows_q8(a,(std::string(label)+".q").c_str());auto qb=quantize_bf16_rows_q8(b,(std::string(label)+".k").c_str());auto qc=quantize_bf16_rows_q8(c,(std::string(label)+".v").c_str());
    std::vector<uint8_t> q;q.reserve(qa.q.size()+qb.q.size()+qc.q.size());q.insert(q.end(),qa.q.begin(),qa.q.end());q.insert(q.end(),qb.q.begin(),qb.q.end());q.insert(q.end(),qc.q.begin(),qc.q.end());
    std::vector<float> sc;sc.reserve(qa.scale.size()+qb.scale.size()+qc.scale.size());sc.insert(sc.end(),qa.scale.begin(),qa.scale.end());sc.insert(sc.end(),qb.scale.begin(),qb.scale.end());sc.insert(sc.end(),qc.scale.begin(),qc.scale.end());
    m.b=upload_bytes_chunked(q.data(),q.size(),label);m.scale=upload_bytes_chunked(sc.data(),sc.size()*4,(std::string(label)+".q8_scale").c_str());return m;
}
static VulkanBuffer upload_concat_bias_f32(const STensor& a,const STensor& b,const STensor& c,const char* label){
    auto x=tensor_to_f32(a),y=tensor_to_f32(b),z=tensor_to_f32(c);std::vector<float> v;v.reserve(x.size()+y.size()+z.size());v.insert(v.end(),x.begin(),x.end());v.insert(v.end(),y.begin(),y.end());v.insert(v.end(),z.begin(),z.end());return upload_bytes_chunked(v.data(),v.size()*4,label);
}

struct LayerGPU{
    VulkanBuffer attn_norm,qkv_bias,sinks,out_bias,mlp_norm,gate_bias;
    DMat qkv,out,gate;
    ExpertView mlp1,mlp2;
};
struct WeightsGPU{
    DMat embedding,unembedding;VulkanBuffer final_norm;std::vector<LayerGPU> layer;
};
struct LayerExpertCache{
    VulkanBuffer b1,s1,bias1,b2,s2,bias2;
    std::vector<int> expert;
    std::vector<uint64_t> age;
};
struct StateGPU{
    VulkanBuffer x,norm,qkv,q,k,v,attn,tmp,router,route_ids,route_w,slot_map;
    VulkanBuffer mlp1_all,mlp_act,mlp2_all,mlp_out,logits,probs,out_token,dummy;
    VulkanBuffer kcache,vcache,rope_cos,rope_sin;
    VulkanBuffer st_b1,st_s1,st_bias1,st_b2,st_s2,st_bias2;
    std::vector<LayerExpertCache> expert_cache;
};
struct GptModel{
    GptConfig c;int ctx=4096;int expert_cache_slots=4;SafeTensorSet st;WeightsGPU w;StateGPU s;
    uint64_t cache_clock=0,cache_hits=0,cache_misses=0,cache_bytes_uploaded=0;
};

static VulkanCompute::Pipeline p_embed,p_embed_q8,p_rms,p_add,p_add_rms,p_add_rms_router,p_add_rms_router_q8,p_mv,p_mv_q8,p_router,p_router_q8,p_qkv_cache,p_attn,p_mx,p_mx_swiglu,p_mx_reduce,p_swiglu,p_reduce,p_gumbel,p_argmax;
static uint32_t workgroup_subgroups(){uint32_t sg=vk.forceSubgroup32?32u:vk.subgroupProperties.subgroupSize;return std::max(1u,256u/sg);}
static uint32_t sg_groups(int rows){uint32_t r=workgroup_subgroups();return (rows+r-1)/r;}
static uint32_t mx_reduce_groups(int rows,int slots){uint32_t r=workgroup_subgroups()/std::max(1,slots);r=std::max(1u,r);return (rows+r-1)/r;}
struct PC4{int a,b,c,d;};struct PCRmsRouter{int n,experts,topk;float eps;};struct PCQKVCache{int pos,ctx,layer,qheads,kvheads,hd,rot_pairs,pad;};struct PCAdd{int n;float scale;int z0,z1;};struct PCRms{int n;float eps;int z0,z1;};struct PCMat{int k,n,has_bias,out_offset;};struct PCRouter{int k,experts,topk,pad;};struct PCRope{int pos,heads,hd,rot_pairs;};struct PCK{int pos,ctx,layer,heads,hd,rot_pairs;};struct PCA{int pos,ctx,layer,qheads,kvheads,hd,sliding;float scale;};struct PCMX{int rows,cols,groups,slots,input_stride,output_stride;};struct PCMXAct{int rows,cols,groups,slots,input_stride,output_stride;float limit,alpha;};struct PCSwi{int n,slots;float limit,alpha;};struct PCGumbel{int n;float inv_temperature;uint32_t seed;uint32_t pad;};

static void make_pipelines(){uint32_t sg32=vk.forceSubgroup32?32u:0u;p_embed=vk.create_pipeline(g_bf16_embed,16,2);p_embed_q8=vk.create_pipeline(g_q8_embed,16,3);p_rms=vk.create_pipeline(g_rms,16,3,sg32);p_add=vk.create_pipeline(g_add,16,2);p_add_rms=vk.create_pipeline(g_add_rms,16,4,sg32);p_add_rms_router=vk.create_pipeline(g_add_rms_router_bf16,16,8,sg32);p_add_rms_router_q8=vk.create_pipeline(g_add_rms_router_q8,16,9,sg32);p_mv=vk.create_pipeline(g_bf16_matvec,16,4,sg32);p_mv_q8=vk.create_pipeline(g_q8_matvec,16,5,sg32);p_router=vk.create_pipeline(g_router_bf16,16,5,sg32);p_router_q8=vk.create_pipeline(g_router_q8,16,6,sg32);p_qkv_cache=vk.create_pipeline(g_qkv_rope_cache,32,6);p_attn=vk.create_pipeline(g_attention,32,5);p_mx=vk.create_pipeline(g_mxfp4_expert,24,6,sg32);p_mx_swiglu=vk.create_pipeline(g_mxfp4_expert_swiglu,32,6,sg32);p_mx_reduce=vk.create_pipeline(g_mxfp4_expert_reduce,24,7,sg32);p_swiglu=vk.create_pipeline(g_swiglu,16,2);p_reduce=vk.create_pipeline(g_reduce_moe,16,3);p_gumbel=vk.create_pipeline(g_gumbel_sample,16,2);p_argmax=vk.create_pipeline(g_argmax,4,2);}
static void barrier(std::initializer_list<VulkanBuffer*> b){vk.compute_barrier(b);}
static void add_rms(VulkanBuffer& x,VulkanBuffer& y,VulkanBuffer& weight,VulkanBuffer& out,int n){
    PCRms pc{n,1e-5f,0,0};
    vk.dispatch(p_add_rms,{&x,&y,&weight,&out},&pc,sizeof(pc),1,1,1);
}
static void add_rms_router(const DMat& router,VulkanBuffer& x,VulkanBuffer& y,VulkanBuffer& norm_weight,VulkanBuffer& norm,VulkanBuffer& bias,VulkanBuffer& ids,VulkanBuffer& weights,int topk){
    PCRmsRouter pc{router.cols,router.rows,topk,1e-5f};
    if(router.q8)
        vk.dispatch(p_add_rms_router_q8,{&x,&y,&norm_weight,&norm,const_cast<VulkanBuffer*>(&router.b),const_cast<VulkanBuffer*>(&router.scale),&bias,&ids,&weights},&pc,sizeof(pc),1,1,1);
    else
        vk.dispatch(p_add_rms_router,{&x,&y,&norm_weight,&norm,const_cast<VulkanBuffer*>(&router.b),&bias,&ids,&weights},&pc,sizeof(pc),1,1,1);
}
static void mv(const DMat& m,VulkanBuffer& x,VulkanBuffer& out,VulkanBuffer& bias,bool has_bias=true){PCMat pc{m.cols,m.rows,has_bias?1:0,0};if(m.q8)vk.dispatch(p_mv_q8,{&out,&x,const_cast<VulkanBuffer*>(&m.b),const_cast<VulkanBuffer*>(&m.scale),&bias},&pc,sizeof(pc),sg_groups(m.rows),1,1);else vk.dispatch(p_mv,{&out,&x,const_cast<VulkanBuffer*>(&m.b),&bias},&pc,sizeof(pc),sg_groups(m.rows),1,1);}
static void route_topk(const DMat& m,VulkanBuffer& x,VulkanBuffer& bias,VulkanBuffer& ids,VulkanBuffer& weights,int topk){
    PCRouter pc{m.cols,m.rows,topk,0};
    if(m.q8)vk.dispatch(p_router_q8,{&x,const_cast<VulkanBuffer*>(&m.b),const_cast<VulkanBuffer*>(&m.scale),&bias,&ids,&weights},&pc,sizeof(pc),1,1,1);
    else vk.dispatch(p_router,{&x,const_cast<VulkanBuffer*>(&m.b),&bias,&ids,&weights},&pc,sizeof(pc),1,1,1);
}

static fs::path model_base_dir(const fs::path& model){return fs::is_directory(model)?model:model.parent_path();}
static fs::path locate_config(const fs::path& model){fs::path d=model_base_dir(model),p=d/"config.json";if(fs::exists(p))return p;p=d.parent_path()/"config.json";if(fs::exists(p))return p;throw std::runtime_error("config.json not found next to checkpoint");}
static fs::path locate_tokenizer(const fs::path& model,const std::string& override_path){if(!override_path.empty())return override_path;fs::path d=model_base_dir(model),p=d/"tokenizer.json";if(fs::exists(p))return p;p=d.parent_path()/"tokenizer.json";if(fs::exists(p))return p;throw std::runtime_error("tokenizer.json not found; pass --tokenizer PATH (for original/, it is normally one directory above)");}

static void load_weights(GptModel& m,const fs::path& model_path){
    m.c=load_config(locate_config(model_path));m.st.load(model_path);auto& c=m.c;
    if(c.hidden!=2880||c.intermediate!=2880||c.head_dim!=64||c.q_heads!=64||c.kv_heads!=8||c.topk!=4)throw std::runtime_error("this Vulkan kernel set targets the released GPT-OSS hidden/head/intermediate layout");
    if(c.experts>128)throw std::runtime_error("router shader currently supports <=128 experts");
    const bool original=m.st.has("embedding.weight");const bool hf=m.st.has("model.embed_tokens.weight");if(!original&&!hf)throw std::runtime_error("unrecognized GPT-OSS SafeTensor naming: expected OpenAI original/ or Hugging Face Transformers shards");
    fprintf(stderr,"GPT-OSS config: L=%d E=%d topk=%d hidden=%d vocab=%d; checkpoint=%s; dense=%s\n",c.layers,c.experts,c.topk,c.hidden,c.vocab,original?"OpenAI original":"HF Transformers",g_dense_q8?"Q8 rowwise":"BF16");
    const STensor& emb=m.st.get(original?"embedding.weight":"model.embed_tokens.weight");
    if(emb.shape.size()!=2||emb.shape[0]!=c.vocab||emb.shape[1]!=c.hidden)throw std::runtime_error("embedding shape mismatch");
    m.w.embedding=upload_mat(emb);m.w.unembedding=upload_mat(m.st.get(original?"unembedding.weight":"lm_head.weight"));m.w.final_norm=upload_f32_vec(m.st.get(original?"norm.scale":"model.norm.weight"));m.w.layer.resize(c.layers);
    for(int l=0;l<c.layers;l++){
        fprintf(stderr,"Loading dense layer %d/%d\n",l+1,c.layers);auto& w=m.w.layer[l];
        if(original){
            std::string b="block."+std::to_string(l)+".";
            w.attn_norm=upload_f32_vec(m.st.get(b+"attn.norm.scale"));w.qkv=upload_mat(m.st.get(b+"attn.qkv.weight"));w.qkv_bias=upload_f32_vec(m.st.get(b+"attn.qkv.bias"));w.sinks=upload_f32_vec(m.st.get(b+"attn.sinks"));w.out=upload_mat(m.st.get(b+"attn.out.weight"));w.out_bias=upload_f32_vec(m.st.get(b+"attn.out.bias"));w.mlp_norm=upload_f32_vec(m.st.get(b+"mlp.norm.scale"));w.gate=upload_mat(m.st.get(b+"mlp.gate.weight"));w.gate_bias=upload_f32_vec(m.st.get(b+"mlp.gate.bias"));w.mlp1=expert_view_original(m.st,b+"mlp.mlp1_weight");w.mlp2=expert_view_original(m.st,b+"mlp.mlp2_weight");
        }else{
            std::string b="model.layers."+std::to_string(l)+".";std::string a=b+"self_attn.";
            w.attn_norm=upload_f32_vec(m.st.get(b+"input_layernorm.weight"));
            const STensor& qw=m.st.get(a+"q_proj.weight"),&kw=m.st.get(a+"k_proj.weight"),&vw=m.st.get(a+"v_proj.weight");w.qkv=upload_concat_bf16_rows(qw,kw,vw,(b+"qkv.concat").c_str());
            w.qkv_bias=upload_concat_bias_f32(m.st.get(a+"q_proj.bias"),m.st.get(a+"k_proj.bias"),m.st.get(a+"v_proj.bias"),(b+"qkv_bias.concat").c_str());
            w.sinks=upload_f32_vec(m.st.get(a+"sinks"));w.out=upload_mat(m.st.get(a+"o_proj.weight"));w.out_bias=upload_f32_vec(m.st.get(a+"o_proj.bias"));
            w.mlp_norm=upload_f32_vec(m.st.get(b+"post_attention_layernorm.weight"));w.gate=upload_mat(m.st.get(b+"mlp.router.weight"));w.gate_bias=upload_f32_vec(m.st.get(b+"mlp.router.bias"));
            std::string e=b+"mlp.experts.";w.mlp1=expert_view_named(m.st,e+"gate_up_proj_blocks",e+"gate_up_proj_scales",e+"gate_up_proj_bias");w.mlp2=expert_view_named(m.st,e+"down_proj_blocks",e+"down_proj_scales",e+"down_proj_bias");
        }
        if(w.qkv.rows!=c.head_dim*(c.q_heads+2*c.kv_heads)||w.qkv.cols!=c.hidden||w.out.rows!=c.hidden||w.out.cols!=c.q_heads*c.head_dim||w.gate.rows!=c.experts||w.gate.cols!=c.hidden)throw std::runtime_error("dense tensor shape mismatch in layer "+std::to_string(l));
        if(w.mlp1.experts!=c.experts||w.mlp2.experts!=c.experts||w.mlp1.rows!=2*c.intermediate||w.mlp1.cols!=c.hidden||w.mlp2.rows!=c.hidden||w.mlp2.cols!=c.intermediate)throw std::runtime_error("expert shape mismatch in layer "+std::to_string(l));
    }
}

static void alloc_state(GptModel& m){
    auto& c=m.c;auto& s=m.s;auto D=[&](size_t n){return vk.create_device_buffer(std::max<size_t>(4,n*4));};
    s.x=D(c.hidden);s.norm=D(c.hidden);s.qkv=D(c.head_dim*(c.q_heads+2*c.kv_heads));s.q=D(c.q_heads*c.head_dim);s.k=D(c.kv_heads*c.head_dim);s.v=D(c.kv_heads*c.head_dim);s.attn=D(c.q_heads*c.head_dim);s.tmp=D(c.hidden);s.router=D(c.experts);
    s.route_ids=vk.create_host_buffer(c.topk*4);s.route_w=D(c.topk);s.slot_map=vk.create_host_buffer(c.topk*4);
    s.mlp1_all=D((size_t)c.topk*2*c.intermediate);s.mlp_act=D((size_t)c.topk*c.intermediate);s.mlp2_all=D((size_t)c.topk*c.hidden);s.mlp_out=D(c.hidden);s.logits=D(c.vocab);s.probs=D(c.vocab);s.out_token=vk.create_host_buffer(4);s.dummy=D(1);vk.clear_buffer(s.dummy);
    size_t kv=(size_t)c.layers*m.ctx*c.kv_heads*c.head_dim;s.kcache=D(kv);s.vcache=D(kv);vk.clear_buffer(s.kcache);vk.clear_buffer(s.vcache);
    int rot_pairs=c.head_dim/2;std::vector<float> co((size_t)m.ctx*rot_pairs),si((size_t)m.ctx*rot_pairs);std::vector<float> inv(rot_pairs);float concentration=1.0f;for(int i=0;i<rot_pairs;i++)inv[i]=1.0f/powf(c.rope_theta,float(2*i)/c.head_dim);if(c.rope_factor>1.0f){concentration=0.1f*logf(c.rope_factor)+1.0f;float low=rot_pairs*logf(c.initial_ctx/(c.ntk_beta*2.0f*3.14159265358979323846f))/logf(c.rope_theta);float high=rot_pairs*logf(c.initial_ctx/(c.ntk_alpha*2.0f*3.14159265358979323846f))/logf(c.rope_theta);for(int i=0;i<rot_pairs;i++){float extra=1.0f/powf(c.rope_theta,float(2*i)/c.head_dim),inter=extra/c.rope_factor,ramp=(i-low)/(high-low),mask=1.0f-std::max(0.0f,std::min(1.0f,ramp));inv[i]=inter*(1.0f-mask)+extra*mask;}}for(int p=0;p<m.ctx;p++)for(int i=0;i<rot_pairs;i++){float a=p*inv[i];co[(size_t)p*rot_pairs+i]=cosf(a)*concentration;si[(size_t)p*rot_pairs+i]=sinf(a)*concentration;}s.rope_cos=upload_bytes_chunked(co.data(),co.size()*4,"rope cosine");s.rope_sin=upload_bytes_chunked(si.data(),si.size()*4,"rope sine");

    if(m.expert_cache_slots<c.topk)throw std::runtime_error("expert cache needs at least top-k slots");
    size_t max_b1=0,max_sc1=0,max_bi1=0,max_b2=0,max_sc2=0,max_bi2=0,total_cache=0;
    s.expert_cache.resize(c.layers);
    for(int l=0;l<c.layers;l++){
        auto& w=m.w.layer[l];auto& ec=s.expert_cache[l];
        max_b1=std::max(max_b1,w.mlp1.block_slice*c.topk);max_sc1=std::max(max_sc1,w.mlp1.scale_slice*c.topk);max_bi1=std::max(max_bi1,w.mlp1.bias_slice*c.topk);
        max_b2=std::max(max_b2,w.mlp2.block_slice*c.topk);max_sc2=std::max(max_sc2,w.mlp2.scale_slice*c.topk);max_bi2=std::max(max_bi2,w.mlp2.bias_slice*c.topk);
        ec.b1=vk.create_device_buffer(w.mlp1.block_slice*m.expert_cache_slots);ec.s1=vk.create_device_buffer(w.mlp1.scale_slice*m.expert_cache_slots);ec.bias1=vk.create_device_buffer(w.mlp1.bias_slice*m.expert_cache_slots);
        ec.b2=vk.create_device_buffer(w.mlp2.block_slice*m.expert_cache_slots);ec.s2=vk.create_device_buffer(w.mlp2.scale_slice*m.expert_cache_slots);ec.bias2=vk.create_device_buffer(w.mlp2.bias_slice*m.expert_cache_slots);
        ec.expert.assign(m.expert_cache_slots,-1);ec.age.assign(m.expert_cache_slots,0);
        total_cache+=(w.mlp1.block_slice+w.mlp1.scale_slice+w.mlp1.bias_slice+w.mlp2.block_slice+w.mlp2.scale_slice+w.mlp2.bias_slice)*(size_t)m.expert_cache_slots;
    }
    // Staging only needs enough space for the at-most-top-k misses of one layer.
    s.st_b1=vk.create_host_buffer(max_b1);s.st_s1=vk.create_host_buffer(max_sc1);s.st_bias1=vk.create_host_buffer(max_bi1);s.st_b2=vk.create_host_buffer(max_b2);s.st_s2=vk.create_host_buffer(max_sc2);s.st_bias2=vk.create_host_buffer(max_bi2);
    fprintf(stderr,"KV cache: %.1f MiB; persistent expert cache: %.1f MiB (%d slots/layer)\n",double(kv*8)/(1024*1024),double(total_cache)/(1024*1024),m.expert_cache_slots);
}

static void stage_experts(GptModel& m,const LayerGPU& w,int layer){
    auto& s=m.s;auto& c=m.c;auto& ec=s.expert_cache[layer];
    int* ids=(int*)s.route_ids.mapped;int* map=(int*)s.slot_map.mapped;
    const int ncache=m.expert_cache_slots;

    // This runs once per MoE layer per token. Avoid heap allocation in the hot path.
    std::array<uint8_t,32> protect{},reserved{};
    for(int z=0;z<c.topk;z++){
        if(ids[z]<0||ids[z]>=c.experts)throw std::runtime_error("router returned invalid expert");
    }
    for(int cs=0;cs<ncache;cs++)
        for(int z=0;z<c.topk;z++)
            if(ec.expert[cs]==ids[z])protect[(size_t)cs]=1;

    struct Miss{int cache_slot;int stage_slot;};
    std::array<Miss,8> misses{};
    int miss_count=0;

    for(int z=0;z<c.topk;z++){
        int e=ids[z],cs=-1;
        for(int q=0;q<ncache;q++)if(ec.expert[q]==e){cs=q;break;}

        if(cs>=0){
            m.cache_hits++;
        }else{
            for(int q=0;q<ncache;q++)
                if(!reserved[(size_t)q]&&!protect[(size_t)q]&&ec.expert[q]<0){cs=q;break;}

            if(cs<0){
                uint64_t oldest=UINT64_MAX;
                for(int q=0;q<ncache;q++){
                    if(!reserved[(size_t)q]&&!protect[(size_t)q]&&ec.age[q]<oldest){
                        oldest=ec.age[q];cs=q;
                    }
                }
            }
            if(cs<0)throw std::runtime_error("expert cache replacement failed");

            int st=miss_count;
            misses[(size_t)miss_count++]={cs,st};

            const uint8_t* b1=w.mlp1.blocks->data()+(size_t)e*w.mlp1.block_slice;
            const uint8_t* s1=w.mlp1.scales->data()+(size_t)e*w.mlp1.scale_slice;
            const uint8_t* i1=w.mlp1.bias->data() +(size_t)e*w.mlp1.bias_slice;
            const uint8_t* b2=w.mlp2.blocks->data()+(size_t)e*w.mlp2.block_slice;
            const uint8_t* s2=w.mlp2.scales->data()+(size_t)e*w.mlp2.scale_slice;
            const uint8_t* i2=w.mlp2.bias->data() +(size_t)e*w.mlp2.bias_slice;

            // Pull the next source pages into the CPU cache while the previous memcpy is retiring.
            __builtin_prefetch(b1,0,0);__builtin_prefetch(s1,0,0);__builtin_prefetch(i1,0,0);
            __builtin_prefetch(b2,0,0);__builtin_prefetch(s2,0,0);__builtin_prefetch(i2,0,0);

            memcpy((uint8_t*)s.st_b1.mapped   +(size_t)st*w.mlp1.block_slice,b1,w.mlp1.block_slice);
            memcpy((uint8_t*)s.st_s1.mapped   +(size_t)st*w.mlp1.scale_slice,s1,w.mlp1.scale_slice);
            memcpy((uint8_t*)s.st_bias1.mapped+(size_t)st*w.mlp1.bias_slice,i1,w.mlp1.bias_slice);
            memcpy((uint8_t*)s.st_b2.mapped   +(size_t)st*w.mlp2.block_slice,b2,w.mlp2.block_slice);
            memcpy((uint8_t*)s.st_s2.mapped   +(size_t)st*w.mlp2.scale_slice,s2,w.mlp2.scale_slice);
            memcpy((uint8_t*)s.st_bias2.mapped+(size_t)st*w.mlp2.bias_slice,i2,w.mlp2.bias_slice);

            ec.expert[cs]=e;
            protect[(size_t)cs]=1;
            m.cache_misses++;
            m.cache_bytes_uploaded+=w.mlp1.block_slice+w.mlp1.scale_slice+w.mlp1.bias_slice+
                                    w.mlp2.block_slice+w.mlp2.scale_slice+w.mlp2.bias_slice;
        }

        reserved[(size_t)cs]=1;
        ec.age[cs]=++m.cache_clock;
        map[z]=cs;
    }

    vk.begin_commands();
    vk.host_to_compute_barrier(s.slot_map);

    if(miss_count){
        vk.host_to_transfer_barrier({&s.st_b1,&s.st_s1,&s.st_bias1,&s.st_b2,&s.st_s2,&s.st_bias2});

        // vkCmdCopyBuffer accepts many regions. Record six copy commands total,
        // rather than six commands for every cache miss.
        std::array<VkBufferCopy,8> r_b1{},r_s1{},r_i1{},r_b2{},r_s2{},r_i2{};
        for(int i=0;i<miss_count;i++){
            int cs=misses[(size_t)i].cache_slot,st=misses[(size_t)i].stage_slot;
            r_b1[(size_t)i]={(VkDeviceSize)((size_t)st*w.mlp1.block_slice),(VkDeviceSize)((size_t)cs*w.mlp1.block_slice),(VkDeviceSize)w.mlp1.block_slice};
            r_s1[(size_t)i]={(VkDeviceSize)((size_t)st*w.mlp1.scale_slice),(VkDeviceSize)((size_t)cs*w.mlp1.scale_slice),(VkDeviceSize)w.mlp1.scale_slice};
            r_i1[(size_t)i]={(VkDeviceSize)((size_t)st*w.mlp1.bias_slice),(VkDeviceSize)((size_t)cs*w.mlp1.bias_slice),(VkDeviceSize)w.mlp1.bias_slice};
            r_b2[(size_t)i]={(VkDeviceSize)((size_t)st*w.mlp2.block_slice),(VkDeviceSize)((size_t)cs*w.mlp2.block_slice),(VkDeviceSize)w.mlp2.block_slice};
            r_s2[(size_t)i]={(VkDeviceSize)((size_t)st*w.mlp2.scale_slice),(VkDeviceSize)((size_t)cs*w.mlp2.scale_slice),(VkDeviceSize)w.mlp2.scale_slice};
            r_i2[(size_t)i]={(VkDeviceSize)((size_t)st*w.mlp2.bias_slice),(VkDeviceSize)((size_t)cs*w.mlp2.bias_slice),(VkDeviceSize)w.mlp2.bias_slice};
        }
        uint32_t n=(uint32_t)miss_count;
        vk.copy_buffer_recorded_regions(s.st_b1,ec.b1,r_b1.data(),n);
        vk.copy_buffer_recorded_regions(s.st_s1,ec.s1,r_s1.data(),n);
        vk.copy_buffer_recorded_regions(s.st_bias1,ec.bias1,r_i1.data(),n);
        vk.copy_buffer_recorded_regions(s.st_b2,ec.b2,r_b2.data(),n);
        vk.copy_buffer_recorded_regions(s.st_s2,ec.s2,r_s2.data(),n);
        vk.copy_buffer_recorded_regions(s.st_bias2,ec.bias2,r_i2.data(),n);

        vk.transfer_to_compute_barrier({&ec.b1,&ec.s1,&ec.bias1,&ec.b2,&ec.s2,&ec.bias2});
    }
}

static uint64_t rng_state=0x123456789abcdefULL;
static uint32_t rnd32(){
    rng_state^=rng_state>>12;
    rng_state^=rng_state<<25;
    rng_state^=rng_state>>27;
    return(uint32_t)((rng_state*0x2545F4914F6CDD1DULL)>>32);
}

static void forward(GptModel& m,int token,int pos,bool need_logits,float temperature){
    auto& c=m.c;auto& s=m.s;
    if(pos>=m.ctx)throw std::runtime_error("context exhausted");

    PC4 ep{token,c.hidden,0,0};
    vk.begin_commands();
    if(m.w.embedding.q8)
        vk.dispatch(p_embed_q8,{&s.x,&m.w.embedding.b,&m.w.embedding.scale},&ep,sizeof(ep),(c.hidden+255)/256,1,1);
    else
        vk.dispatch(p_embed,{&s.x,&m.w.embedding.b},&ep,sizeof(ep),(c.hidden+255)/256,1,1);
    barrier({&s.x});

    // Prime layer 0's pre-attention RMSNorm once. Thereafter the previous
    // layer's residual-add+RMS kernel produces the next layer's normalized input.
    PCRms nr0{c.hidden,1e-5f,0,0};
    vk.dispatch(p_rms,{&s.norm,&s.x,&m.w.layer[0].attn_norm},&nr0,sizeof(nr0),1,1,1);
    barrier({&s.norm});

    for(int l=0;l<c.layers;l++){
        auto& w=m.w.layer[l];

        mv(w.qkv,s.norm,s.qkv,w.qkv_bias,true);
        barrier({&s.qkv});

        PCQKVCache qc{pos,m.ctx,l,c.q_heads,c.kv_heads,c.head_dim,c.head_dim/2,0};
        int qkv_tasks=c.q_heads*(c.head_dim/2)+c.kv_heads*(c.head_dim/2)+c.kv_heads*c.head_dim;
        vk.dispatch(p_qkv_cache,{&s.qkv,&s.q,&s.kcache,&s.vcache,&s.rope_cos,&s.rope_sin},
                    &qc,sizeof(qc),(qkv_tasks+255)/256,1,1);
        // Only the just-written K/V slice needs a compute dependency before attention;
        // previous positions were completed by earlier queue submissions.
        VkDeviceSize kv_off=(VkDeviceSize)(((size_t)l*m.ctx+(size_t)pos)*c.kv_heads*c.head_dim*4ull);
        VkDeviceSize kv_bytes=(VkDeviceSize)((size_t)c.kv_heads*c.head_dim*4ull);
        VulkanBuffer kc_written=vk.descriptor_view(s.kcache,kv_off,kv_bytes);
        VulkanBuffer vc_written=vk.descriptor_view(s.vcache,kv_off,kv_bytes);
        barrier({&s.q,&kc_written,&vc_written});

        PCA ap{pos,m.ctx,l,c.q_heads,c.kv_heads,c.head_dim,(l%2==0)?c.sliding:0,1.0f/sqrtf((float)c.head_dim)};
        vk.dispatch(p_attn,{&s.q,&s.kcache,&s.vcache,&w.sinks,&s.attn},&ap,sizeof(ap),c.q_heads,1,1);
        barrier({&s.attn});

        mv(w.out,s.attn,s.tmp,w.out_bias,true);
        barrier({&s.tmp});

        // Fuse attention residual + MLP RMSNorm + router matvec + top-k selection.
        // This is the last GPU work before the unavoidable staged-expert host sync.
        add_rms_router(w.gate,s.x,s.tmp,w.mlp_norm,s.norm,w.gate_bias,
                       s.route_ids,s.route_w,c.topk);
        barrier({&s.x,&s.norm,&s.route_w});

        // This synchronization remains necessary for the staged expert cache:
        // CPU code must know the routed IDs before it can DMA missing experts.
        vk.compute_to_host_barrier(s.route_ids);
        vk.end_commands();
        vk.submit_and_wait();

        stage_experts(m,w,l);
        auto& ec=s.expert_cache[l];

        if(workgroup_subgroups() >= (uint32_t)c.topk){
            // Fast GPT-OSS path (wave32/wave64):
            //   MXFP4 gate+up matvec + SwiGLU in one dispatch
            //   MXFP4 down matvec + top-k route reduction in one dispatch
            PCMXAct e1{w.mlp1.rows,w.mlp1.cols,w.mlp1.groups,c.topk,0,c.intermediate,
                       c.swiglu_limit,1.702f};
            vk.dispatch(p_mx_swiglu,
                        {&s.mlp_act,&s.norm,&ec.b1,&ec.s1,&ec.bias1,&s.slot_map},
                        &e1,sizeof(e1),sg_groups(w.mlp1.rows),c.topk,1);
            barrier({&s.mlp_act});

            PCMX e2{w.mlp2.rows,w.mlp2.cols,w.mlp2.groups,c.topk,c.intermediate,w.mlp2.rows};
            vk.dispatch(p_mx_reduce,
                        {&s.mlp_out,&s.mlp_act,&ec.b2,&ec.s2,&ec.bias2,&s.slot_map,&s.route_w},
                        &e2,sizeof(e2),mx_reduce_groups(w.mlp2.rows,c.topk),1,1);
            barrier({&s.mlp_out});
        }else{
            // Conservative fallback for a device exposing too few subgroups/workgroup
            // to map all top-k routes into one fused down-projection workgroup.
            PCMX e1{w.mlp1.rows,w.mlp1.cols,w.mlp1.groups,c.topk,0,w.mlp1.rows};
            vk.dispatch(p_mx,{&s.mlp1_all,&s.norm,&ec.b1,&ec.s1,&ec.bias1,&s.slot_map},
                        &e1,sizeof(e1),sg_groups(w.mlp1.rows),c.topk,1);
            barrier({&s.mlp1_all});

            PCSwi sw{c.intermediate,c.topk,c.swiglu_limit,1.702f};
            vk.dispatch(p_swiglu,{&s.mlp1_all,&s.mlp_act},&sw,sizeof(sw),
                        (c.intermediate+255)/256,c.topk,1);
            barrier({&s.mlp_act});

            PCMX e2{w.mlp2.rows,w.mlp2.cols,w.mlp2.groups,c.topk,c.intermediate,w.mlp2.rows};
            vk.dispatch(p_mx,{&s.mlp2_all,&s.mlp_act,&ec.b2,&ec.s2,&ec.bias2,&s.slot_map},
                        &e2,sizeof(e2),sg_groups(w.mlp2.rows),c.topk,1);
            barrier({&s.mlp2_all});

            PC4 rd{c.hidden,c.topk,0,0};
            vk.dispatch(p_reduce,{&s.mlp2_all,&s.route_w,&s.mlp_out},&rd,sizeof(rd),
                        (c.hidden+255)/256,1,1);
            barrier({&s.mlp_out});
        }

        if(l+1<c.layers){
            // x += MoE output and precompute the next layer's attention RMSNorm.
            add_rms(s.x,s.mlp_out,m.w.layer[l+1].attn_norm,s.norm,c.hidden);
            barrier({&s.x,&s.norm});
        }else{
            PCAdd ad{c.hidden,1.0f,0,0};
            vk.dispatch(p_add,{&s.x,&s.mlp_out},&ad,sizeof(ad),(c.hidden+255)/256,1,1);
            barrier({&s.x});
        }
    }

    if(need_logits){
        PCRms nr{c.hidden,1e-5f,0,0};
        vk.dispatch(p_rms,{&s.norm,&s.x,&m.w.final_norm},&nr,sizeof(nr),1,1,1);
        barrier({&s.norm});
        mv(m.w.unembedding,s.norm,s.logits,s.dummy,false);
        barrier({&s.logits});

        if(temperature==0.0f){
            PC4 a{c.vocab,0,0,0};
            vk.dispatch(p_argmax,{&s.logits,&s.out_token},&a,4,1,1,1);
        }else{
            PCGumbel sm{c.vocab,1.0f/temperature,rnd32(),0};
            vk.dispatch(p_gumbel,{&s.logits,&s.out_token},&sm,sizeof(sm),1,1,1);
        }
        // Sampling is now part of the same submission as the logits calculation.
        vk.compute_to_host_barrier(s.out_token);
    }

    vk.end_commands();
    vk.submit_and_wait();
}

static int sample_token(GptModel& m){
    return *(volatile int*)m.s.out_token.mapped;
}
static void reset_kv(GptModel& m){vk.clear_buffer(m.s.kcache);vk.clear_buffer(m.s.vcache);}

// -----------------------------------------------------------------------------
// Harmony prompt rendering and generation

struct Turn{std::string user,assistant;};
static std::string date_ymd(){time_t tt=time(nullptr);struct tm tm{};localtime_r(&tt,&tm);char b[32];strftime(b,sizeof(b),"%Y-%m-%d",&tm);return b;}
static std::string harmony_prompt(const std::vector<Turn>& history,const std::string& user,const std::string& reasoning){
    std::string s;
    s += "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: "+date_ymd()+"\n\nReasoning: "+reasoning+"\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>";
    for(const auto& t:history){s += "<|start|>user<|message|>"+t.user+"<|end|>";s += "<|start|>assistant<|channel|>final<|message|>"+t.assistant+"<|return|>";}
    s += "<|start|>user<|message|>"+user+"<|end|><|start|>assistant";
    return s;
}
static bool tail_eq(const std::vector<int>& a,const std::vector<int>& b){if(a.size()<b.size())return false;size_t q=a.size()-b.size();for(size_t i=0;i<b.size();i++)if(a[q+i]!=b[i])return false;return true;}

static std::string run_prompt(GptModel& m,HarmonyTokenizer& tok,const std::string& rendered,int max_new,float temp,bool raw){
    std::vector<int> ids=tok.encode(rendered);if(ids.empty())throw std::runtime_error("prompt tokenized empty");if((int)ids.size()>=m.ctx)throw std::runtime_error("prompt exceeds context");fprintf(stderr,"[Prefill] %zu tokens\n",ids.size());auto t0=std::chrono::steady_clock::now();for(size_t i=0;i<ids.size();i++){bool last=i+1==ids.size();forward(m,ids[i],(int)i,last,temp);if((i+1)%8==0||last){fprintf(stderr,"\r[Prefill] %zu/%zu",i+1,ids.size());fflush(stderr);}}auto t1=std::chrono::steady_clock::now();double sec=std::chrono::duration<double>(t1-t0).count();fprintf(stderr,"\r[Prefill] %.2fs, %.2f tok/s                \n",sec,ids.size()/std::max(sec,1e-9));{uint64_t q=m.cache_hits+m.cache_misses;fprintf(stderr,"[Expert cache] hits=%llu misses=%llu hit-rate=%.1f%% uploaded=%.2f GiB\n",(unsigned long long)m.cache_hits,(unsigned long long)m.cache_misses,q?100.0*double(m.cache_hits)/double(q):0.0,double(m.cache_bytes_uploaded)/(1024.0*1024.0*1024.0));}int root=sample_token(m);int pos=(int)ids.size();int ret=tok.special("<|return|>"),eot=tok.special("<|endoftext|>");std::vector<int> final_prefix=tok.encode("<|channel|>final<|message|>");std::vector<int> generated;bool in_final=raw;std::string final_text;auto g0=std::chrono::steady_clock::now();int emitted=0;
    uint64_t gen_hits0=m.cache_hits,gen_misses0=m.cache_misses,gen_bytes0=m.cache_bytes_uploaded;
    fprintf(stderr,"[Generation] started; analysis is hidden until the final channel (use --raw-harmony to display it)\n");
    while(emitted<max_new&&pos<m.ctx){if(root==ret||root==eot)break;generated.push_back(root);if(raw){std::string z=tok.decode_one(root);fwrite(z.data(),1,z.size(),stdout);fflush(stdout);}else if(!in_final){if(tail_eq(generated,final_prefix)){in_final=true;generated.resize(generated.size()-final_prefix.size());}}else{std::string z=tok.decode_one(root);if(!tok.is_special(root)){final_text+=z;fwrite(z.data(),1,z.size(),stdout);fflush(stdout);}}
        forward(m,root,pos,true,temp);pos++;root=sample_token(m);emitted++;
        if((emitted%8)==0){
            uint64_t gh=m.cache_hits-gen_hits0,gm=m.cache_misses-gen_misses0,gq=gh+gm;
            double gib=double(m.cache_bytes_uploaded-gen_bytes0)/(1024.0*1024.0*1024.0);
            fprintf(stderr,"\r[Generation progress] %d tokens%s; cache hit-rate %.1f%%; uploaded %.2f GiB   ",emitted,in_final?" (final)":" (hidden analysis)",gq?100.0*double(gh)/double(gq):0.0,gib);
            fflush(stderr);
        }
    }
    if(emitted>=8)fprintf(stderr,"\n");
    if(!raw&&!in_final){final_text=tok.decode(generated);fwrite(final_text.data(),1,final_text.size(),stdout);}if(raw)final_text=tok.decode(generated);printf("\n");double gs=std::chrono::duration<double>(std::chrono::steady_clock::now()-g0).count();fprintf(stderr,"[Generation] %d tokens, %.2f tok/s\n",emitted,emitted/std::max(gs,1e-9));{uint64_t q=m.cache_hits+m.cache_misses;fprintf(stderr,"[Expert cache total] hits=%llu misses=%llu hit-rate=%.1f%% uploaded=%.2f GiB\n",(unsigned long long)m.cache_hits,(unsigned long long)m.cache_misses,q?100.0*double(m.cache_hits)/double(q):0.0,double(m.cache_bytes_uploaded)/(1024.0*1024.0*1024.0));}return final_text;
}

static void usage(const char* a){fprintf(stderr,"Usage: %s -m MODEL_OR_DIR [-p PROMPT|-i] [-c 4096] [-n 512] [-t 0.7] [--expert-cache N] [--dense-q8] [--reasoning low|medium|high] [--tokenizer tokenizer.json] [--raw-harmony] [--device N]\n",a);fprintf(stderr,"Checkpoint: pass either the HF repo directory (sharded SafeTensors) or original/model.safetensors / original/. tokenizer.json is found beside the model or one directory above original/.\n");}
int main(int argc,char**argv){try{
    std::string model,prompt,tokenizer_path,reasoning="medium";int ctx=4096,max_new=512,device=-1,expert_cache=4;float temp=0.7f;bool interactive=false,raw=false,dense_q8=false;
    for(int i=1;i<argc;i++){std::string a=argv[i];auto need=[&](){if(i+1>=argc)throw std::runtime_error("missing value after "+a);return std::string(argv[++i]);};if(a=="-m"||a=="--model")model=need();else if(a=="-p"||a=="--prompt")prompt=need();else if(a=="-i"||a=="--interactive")interactive=true;else if(a=="-c"||a=="--ctx")ctx=std::stoi(need());else if(a=="-n"||a=="--max-new")max_new=std::stoi(need());else if(a=="-t"||a=="--temperature")temp=std::stof(need());else if(a=="--tokenizer")tokenizer_path=need();else if(a=="--reasoning")reasoning=need();else if(a=="--raw-harmony")raw=true;else if(a=="--device")device=std::stoi(need());else if(a=="--expert-cache")expert_cache=std::stoi(need());else if(a=="--dense-q8")dense_q8=true;else if(a=="-h"||a=="--help"){usage(argv[0]);return 0;}else throw std::runtime_error("unknown argument: "+a);}
    if(model.empty()){usage(argv[0]);return 2;}if(reasoning!="low"&&reasoning!="medium"&&reasoning!="high")throw std::runtime_error("--reasoning must be low, medium, or high");if(ctx<=0||max_new<=0||temp<0||expert_cache<4||expert_cache>32)throw std::runtime_error("invalid numeric option (expert cache must be 4..32)");
    fs::path mp=model;HarmonyTokenizer tok;fs::path tp=locate_tokenizer(mp,tokenizer_path);fprintf(stderr,"Loading tokenizer %s\n",tp.c_str());tok.load(tp);
    vk.init(device);make_pipelines();g_dense_q8=dense_q8;GptModel m;load_weights(m,mp);m.ctx=std::min(ctx,m.c.max_ctx);m.expert_cache_slots=expert_cache;if(m.ctx<128)throw std::runtime_error("context too small");alloc_state(m);fprintf(stderr,"Ready: context=%d, temperature=%.3f, reasoning=%s, dense=%s\n",m.ctx,temp,reasoning.c_str(),g_dense_q8?"q8":"bf16");
    if(interactive){std::vector<Turn> hist;std::string line;for(;;){printf("\nUser: ");fflush(stdout);if(!std::getline(std::cin,line))break;if(line=="/exit"||line=="/quit")break;if(line=="/reset"){hist.clear();printf("history cleared\n");continue;}reset_kv(m);std::string rendered=harmony_prompt(hist,line,reasoning);printf("Assistant: ");fflush(stdout);std::string ans=run_prompt(m,tok,rendered,max_new,temp,raw);if(!raw)hist.push_back({line,ans});}}
    else{if(prompt.empty()){std::ostringstream ss;ss<<std::cin.rdbuf();prompt=ss.str();}if(prompt.empty())throw std::runtime_error("no prompt supplied");reset_kv(m);std::string rendered=harmony_prompt({},prompt,reasoning);run_prompt(m,tok,rendered,max_new,temp,raw);}return 0;
 }catch(const std::exception& e){fprintf(stderr,"fatal: %s\n",e.what());return 1;}}
