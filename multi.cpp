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
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <signal.h>
#endif

// GPT-OSS Vulkan inference from a single GGUF checkpoint.
// Supports the standard GPT-OSS Q4_0 mixture: Q4_0/Q8_0/F32 dense tensors plus Q4_0 or native MXFP4 MoE experts.
// Transformer layers and their KV cache can be split across multiple Vulkan GPUs.
// Build:
//   g++ -O3 -DNDEBUG -std=c++17 gptoss_vulkan_gguf_multigpu.cpp -o gptoss_vk \
//       $(pkg-config --cflags --libs vulkan shaderc libpcre2-8)
// Example (24-layer GPT-OSS-20B across 3 GPUs):
//   ./gptoss_vk -m gpt-oss-20b-Q4_0.gguf --devices 0,1,2 --layer-split 8,8,8 \
//       -c 4096 -n 512 -t 0.7 -p "Explain Vulkan subgroups"
//
// Quantized GGUF blocks are losslessly repacked at load into aligned quant/scales buffers.
// Q4_0/MXFP4 experts stay resident on the GPU that owns their layer; there is no per-token expert DMA cache.

namespace fs = std::filesystem;

// -----------------------------------------------------------------------------
// Tiny JSON parser used by tokenizer.json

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
// Exact ByteLevel-BPE tokenizer path for GPT-OSS / o200k_harmony.
// By default the vocabulary + merge list come directly from GGUF metadata;
// tokenizer.json remains available as an explicit --tokenizer override.

class GGUFFile;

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
    void load_gguf(const GGUFFile& gguf);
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
        for(const char* q: required) if(!specials_.count(q)) throw std::runtime_error(std::string("Harmony special token missing from tokenizer source: ")+q);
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

    // Optional timestamp profiler. The pool exists for the lifetime of the device,
    // but timestamp commands are recorded only when --profile is active.
    static constexpr uint32_t PROFILE_QUERY_CAPACITY = 2048;
    VkQueryPool profileQueryPool = VK_NULL_HANDLE;
    float timestampPeriodNs = 1.0f;
    uint32_t timestampValidBits = 0;
    bool profileRecording = false;
    uint32_t profileNextQuery = 0;
    struct ProfileEvent { std::string label; uint32_t beginQuery=0, endQuery=0; };
    std::vector<ProfileEvent> profileEvents;
    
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
        timestampPeriodNs = properties2.properties.limits.timestampPeriod;
        timestampValidBits = queueFamilies[queueFamily].timestampValidBits;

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

        if (timestampValidBits != 0) {
            VkQueryPoolCreateInfo qpi{};
            qpi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpi.queryCount = PROFILE_QUERY_CAPACITY;
            check(vkCreateQueryPool(device, &qpi, nullptr, &profileQueryPool), "vkCreateQueryPool(timestamp)");
        }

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

    void profile_begin_command(bool enable) {
        profileRecording = enable && profileQueryPool != VK_NULL_HANDLE && timestampValidBits != 0;
        profileNextQuery = 0;
        profileEvents.clear();
        if (profileRecording) vkCmdResetQueryPool(cmdBuf, profileQueryPool, 0, PROFILE_QUERY_CAPACITY);
    }

    int profile_begin_event(const std::string& label, VkPipelineStageFlagBits stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) {
        if (!profileRecording) return -1;
        if (profileNextQuery + 2 > PROFILE_QUERY_CAPACITY) throw std::runtime_error("timestamp profile query pool exhausted");
        ProfileEvent e; e.label = label; e.beginQuery = profileNextQuery++; e.endQuery = profileNextQuery++;
        vkCmdWriteTimestamp(cmdBuf, stage, profileQueryPool, e.beginQuery);
        profileEvents.push_back(std::move(e));
        return (int)profileEvents.size()-1;
    }

    void profile_end_event(int eventIndex, VkPipelineStageFlagBits stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) {
        if (eventIndex < 0) return;
        vkCmdWriteTimestamp(cmdBuf, stage, profileQueryPool, profileEvents[(size_t)eventIndex].endQuery);
    }

    std::vector<std::pair<std::string,double>> profile_collect_us() {
        std::vector<std::pair<std::string,double>> out;
        if (!profileRecording || profileNextQuery == 0) return out;
        std::vector<uint64_t> values(profileNextQuery);
        check(vkGetQueryPoolResults(device, profileQueryPool, 0, profileNextQuery,
                                    values.size()*sizeof(uint64_t), values.data(), sizeof(uint64_t),
                                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
              "vkGetQueryPoolResults(timestamp)");
        uint64_t mask = timestampValidBits >= 64 ? ~0ull : ((1ull << timestampValidBits) - 1ull);
        out.reserve(profileEvents.size());
        for (const auto& e : profileEvents) {
            uint64_t a = values[e.beginQuery] & mask, b = values[e.endQuery] & mask;
            uint64_t ticks = (b - a) & mask;
            out.emplace_back(e.label, (double)ticks * (double)timestampPeriodNs / 1000.0);
        }
        return out;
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


    void compute_to_transfer_barrier(VulkanBuffer& buffer) {
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = buffer.handle;
        barrier.offset = buffer.descriptorOffset;
        barrier.size = buffer.descriptorRange ? buffer.descriptorRange : buffer.size;
        vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 1, &barrier, 0, nullptr);
    }

    void transfer_to_host_barrier(VulkanBuffer& buffer) {
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = buffer.handle;
        barrier.offset = buffer.descriptorOffset;
        barrier.size = buffer.descriptorRange ? buffer.descriptorRange : buffer.size;
        vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 0, nullptr, 1, &barrier, 0, nullptr);
    }

    ~VulkanCompute() {
        if (device) vkDeviceWaitIdle(device);
        if (globalDescPool) vkDestroyDescriptorPool(device, globalDescPool, nullptr);
        if (profileQueryPool) vkDestroyQueryPool(device, profileQueryPool, nullptr);
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (cmdBuf) vkFreeCommandBuffers(device, cmdPool, 1, &cmdBuf);
        if (cmdPool) vkDestroyCommandPool(device, cmdPool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};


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

static const char* g_attention_legacy = R"GLSL(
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

static const char* g_attention_fast = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=128) in;
layout(set=0,binding=0) readonly buffer Q{float q[];};
layout(set=0,binding=1) readonly buffer KC{float kc[];};
layout(set=0,binding=2) readonly buffer VC{float vc[];};
layout(set=0,binding=3) readonly buffer SN{float sinks[];};
layout(set=0,binding=4) writeonly buffer O{float o[];};
layout(push_constant) uniform PC{int pos;int ctx;int layer;int qheads;int kvheads;int hd;int sliding;float scale;}pc;

// Decode attention specialized for GPT-OSS head_dim=64 and ctx<=4096.
// One workgroup owns one Q head. Threads own KV positions for Q.K, then
// pairs of threads own output dimensions for the V reduction. Subgroup
// reductions collapse max/sum with only a few workgroup barriers.
shared float score_w[4096];
shared float red[8];
shared float out_part[128];

void main(){
    int tid=int(gl_LocalInvocationID.x);
    int h=int(gl_WorkGroupID.x);
    if(h>=pc.qheads)return;

    int kvh=h*pc.kvheads/pc.qheads;
    int kvdim=pc.kvheads*pc.hd;
    int qoff=h*pc.hd;
    int start=(pc.sliding>0)?max(0,pc.pos-pc.sliding+1):0;
    int n=pc.pos-start+1;
    int layer0=pc.layer*pc.ctx*kvdim;

    float lm=-3.402823e38;
    for(int idx=tid;idx<n;idx+=128){
        int pp=start+idx;
        int ko=layer0+pp*kvdim+kvh*pc.hd;
        float z=0.0;
        for(int j=0;j<64;j++)z+=q[qoff+j]*kc[ko+j];
        z*=pc.scale;
        score_w[idx]=z;
        lm=max(lm,z);
    }
    lm=subgroupMax(lm);
    if(subgroupElect())red[int(gl_SubgroupID)]=lm;
    barrier();
    if(tid==0){
        float gm=sinks[h];
        for(int i=0;i<int(gl_NumSubgroups);i++)gm=max(gm,red[i]);
        red[0]=gm;
    }
    barrier();
    float gm=red[0];

    float ls=0.0;
    for(int idx=tid;idx<n;idx+=128){
        float w=exp(score_w[idx]-gm);
        score_w[idx]=w;
        ls+=w;
    }
    ls=subgroupAdd(ls);
    if(subgroupElect())red[int(gl_SubgroupID)]=ls;
    barrier();
    if(tid==0){
        float den=exp(sinks[h]-gm);
        for(int i=0;i<int(gl_NumSubgroups);i++)den+=red[i];
        red[0]=den;
    }
    barrier();
    float invden=1.0/red[0];

    int od=tid&63;
    int parity=tid>>6;
    float ov=0.0;
    for(int idx=parity;idx<n;idx+=2){
        int pp=start+idx;
        int vo=layer0+pp*kvdim+kvh*pc.hd+od;
        ov+=score_w[idx]*vc[vo];
    }
    out_part[tid]=ov;
    barrier();
    if(tid<64)o[qoff+tid]=(out_part[tid]+out_part[tid+64])*invden;
}
)GLSL";

static const char* g_add_rms_router_f32 = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) buffer X{float x[];};
layout(set=0,binding=1) readonly buffer Y{float y[];};
layout(set=0,binding=2) readonly buffer NW{float nw[];};
layout(set=0,binding=3) buffer N{float norm[];};
layout(set=0,binding=4) readonly buffer W{float w[];};
layout(set=0,binding=5) readonly buffer B{float bias[];};
layout(set=0,binding=6) writeonly buffer IDs{int ids[];};
layout(set=0,binding=7) writeonly buffer RW{float rw[];};
layout(push_constant) uniform PC{int n;int experts;int topk;float eps;}pc;
shared float partial[32];
shared float logits[128];

void main(){
    int t=int(gl_LocalInvocationID.x);
    float ss=0.0;
    for(int i=t;i<pc.n;i+=256){float v=x[i]+y[i];x[i]=v;ss+=v*v;}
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
        for(int c=lane;c<pc.n;c+=int(gl_SubgroupSize))v+=w[base+c]*norm[c];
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
            float scale=e8m0_scale(byte_at_scales(si));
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
            float scale=e8m0_scale(byte_at_scales(si));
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
            float scale=e8m0_scale(byte_at_scales(si));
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
static const char* g_argmax_stage1 = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_shuffle_relative : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer L{float l[];};
layout(set=0,binding=1) writeonly buffer OV{float ov[];};
layout(set=0,binding=2) writeonly buffer OI{int oi[];};
layout(push_constant) uniform PC{int n;int groups;int z0;int z1;}pc;
shared float sv[8];
shared int si[8];
void main(){
    int lid=int(gl_LocalInvocationID.x), lane=int(gl_SubgroupInvocationID), sg=int(gl_SubgroupID);
    int gid=int(gl_WorkGroupID.x)*256+lid;
    int stride=pc.groups*256;
    float best=-3.402823e38; int bi=0;
    for(int i=gid;i<pc.n;i+=stride){float v=l[i];if(v>best){best=v;bi=i;}}
    // Reduce value+index within each subgroup without ballot dependencies.
    for(int off=int(gl_SubgroupSize)>>1;off>0;off>>=1){
        float v=subgroupShuffleDown(best,uint(off));
        int idx=subgroupShuffleDown(bi,uint(off));
        if(lane<off && v>best){best=v;bi=idx;}
    }
    if(subgroupElect()){sv[sg]=best;si[sg]=bi;}
    barrier();
    if(sg==0){
        best=(lane<int(gl_NumSubgroups))?sv[lane]:-3.402823e38;
        bi=(lane<int(gl_NumSubgroups))?si[lane]:0;
        for(int off=int(gl_SubgroupSize)>>1;off>0;off>>=1){
            float v=subgroupShuffleDown(best,uint(off));
            int idx=subgroupShuffleDown(bi,uint(off));
            if(lane<off && v>best){best=v;bi=idx;}
        }
        if(subgroupElect()){ov[gl_WorkGroupID.x]=best;oi[gl_WorkGroupID.x]=bi;}
    }
}
)GLSL";

static const char* g_argmax_stage2 = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_shuffle_relative : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) readonly buffer V{float v[];};
layout(set=0,binding=1) readonly buffer I{int idx[];};
layout(set=0,binding=2) writeonly buffer O{int o[];};
layout(push_constant) uniform PC{int n;int z0;int z1;int z2;}pc;
shared float sv[8];
shared int si[8];
void main(){
    int lane=int(gl_SubgroupInvocationID), sg=int(gl_SubgroupID), t=int(gl_LocalInvocationID.x);
    float best=(t<pc.n)?v[t]:-3.402823e38; int bi=(t<pc.n)?idx[t]:0;
    for(int off=int(gl_SubgroupSize)>>1;off>0;off>>=1){
        float q=subgroupShuffleDown(best,uint(off)); int qi=subgroupShuffleDown(bi,uint(off));
        if(lane<off && q>best){best=q;bi=qi;}
    }
    if(subgroupElect()){sv[sg]=best;si[sg]=bi;}
    barrier();
    if(sg==0){
        best=(lane<int(gl_NumSubgroups))?sv[lane]:-3.402823e38; bi=(lane<int(gl_NumSubgroups))?si[lane]:0;
        for(int off=int(gl_SubgroupSize)>>1;off>0;off>>=1){
            float q=subgroupShuffleDown(best,uint(off)); int qi=subgroupShuffleDown(bi,uint(off));
            if(lane<off && q>best){best=q;bi=qi;}
        }
        if(subgroupElect())o[0]=bi;
    }
}
)GLSL";

// -----------------------------------------------------------------------------



// -----------------------------------------------------------------------------
// Native GGUF Q4_0 / Q8_0 kernels. Quant bytes and scales are losslessly
// separated once at model load so shader reads are aligned and cache-friendly.
//
// IMPORTANT: each 16/32-lane segment processes a different quant block.  Do not
// use subgroupBroadcast(scale, segment_base) here: the broadcast ID would differ
// between invocations in the same subgroup and is not dynamically uniform, which
// makes the result undefined in SPIR-V/Vulkan.  Each segment therefore reads its
// own scale directly; those reads are tiny and cache-hot compared with the weight
// traffic, and this is correct on both wave32 and wave64 devices.

static const char* g_gguf_q4_embed = R"GLSL(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer Q{uint q[];};
layout(set=0,binding=2) readonly buffer S{uint sc[];};
layout(push_constant) uniform PC{int token;int dim;int z0;int z1;}pc;
uint qbyte(int i){uint z=q[i>>2];return(z>>uint((i&3)*8))&255u;}
float scale_at(int i){vec2 h=unpackHalf2x16(sc[i>>1]);return(i&1)==0?h.x:h.y;}
void main(){int c=int(gl_GlobalInvocationID.x);if(c>=pc.dim)return;int block=c>>5,j=c&31,blocks=pc.dim>>5,bi=pc.token*blocks+block;uint qb=qbyte(bi*16+(j&15));int v=int(j<16?(qb&15u):(qb>>4))-8;o[c]=scale_at(bi)*float(v);}
)GLSL";

static const char* g_gguf_q8_embed = R"GLSL(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer Q{uint q[];};
layout(set=0,binding=2) readonly buffer S{uint sc[];};
layout(push_constant) uniform PC{int token;int dim;int z0;int z1;}pc;
uint qbyte(int i){uint z=q[i>>2];return(z>>uint((i&3)*8))&255u;}
float scale_at(int i){vec2 h=unpackHalf2x16(sc[i>>1]);return(i&1)==0?h.x:h.y;}
void main(){int c=int(gl_GlobalInvocationID.x);if(c>=pc.dim)return;int block=c>>5,j=c&31,blocks=pc.dim>>5,bi=pc.token*blocks+block;int v=int(qbyte(bi*32+j));if(v>=128)v-=256;o[c]=scale_at(bi)*float(v);}
)GLSL";

static const char* g_gguf_f32_embed = R"GLSL(
#version 450
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer W{float w[];};
layout(push_constant) uniform PC{int token;int dim;int z0;int z1;}pc;
void main(){int c=int(gl_GlobalInvocationID.x);if(c<pc.dim)o[c]=w[pc.token*pc.dim+c];}
)GLSL";

static const char* g_gguf_q4_matvec = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer X{float x[];};
layout(set=0,binding=2) readonly buffer Q{uint q[];};
layout(set=0,binding=3) readonly buffer S{uint sc[];};
layout(set=0,binding=4) readonly buffer B{float bias[];};
layout(push_constant) uniform PC{int k;int n;int has_bias;int out_offset;}pc;
float scale_at(int i){vec2 h=unpackHalf2x16(sc[i>>1]);return(i&1)==0?h.x:h.y;}
void main(){
    int row=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID);
    if(row>=pc.n)return;
    int lane=int(gl_SubgroupInvocationID);
    int block_lane=lane>>2;      // 4 lanes cooperatively consume one Q4_0 block
    int word=lane&3;             // each lane loads one unique packed uint
    int blocks_per_wave=int(gl_SubgroupSize)>>2;
    int blocks=pc.k>>5;
    float sum=0.0;
    for(int b0=0;b0<blocks;b0+=blocks_per_wave){
        int b=b0+block_lane;
        if(b<blocks){
            int bi=row*blocks+b;
            float d=scale_at(bi);
            uint z=q[bi*4+word];
            int xbase=b*32+word*4;
            for(int j=0;j<4;j++){
                uint qb=(z>>uint(j*8))&255u;
                int q0=int(qb&15u)-8;
                int q1=int(qb>>4)-8;
                int xi=xbase+j;
                sum+=d*(float(q0)*x[xi]+float(q1)*x[xi+16]);
            }
        }
    }
    sum=subgroupAdd(sum);
    if(subgroupElect())o[pc.out_offset+row]=sum+(pc.has_bias!=0?bias[row]:0.0);
}
)GLSL";

static const char* g_gguf_q8_matvec = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer X{float x[];};
layout(set=0,binding=2) readonly buffer Q{uint q[];};
layout(set=0,binding=3) readonly buffer S{uint sc[];};
layout(set=0,binding=4) readonly buffer B{float bias[];};
layout(push_constant) uniform PC{int k;int n;int has_bias;int out_offset;}pc;
uint qbyte(int i){uint z=q[i>>2];return(z>>uint((i&3)*8))&255u;}
float scale_at(int i){vec2 h=unpackHalf2x16(sc[i>>1]);return(i&1)==0?h.x:h.y;}
void main(){int row=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID);if(row>=pc.n)return;int lane=int(gl_SubgroupInvocationID),seg=lane>>5,sub=lane&31,segments=max(1,int(gl_SubgroupSize)>>5),blocks=pc.k>>5;float sum=0.0;for(int b0=0;b0<blocks;b0+=segments){int b=b0+seg;if(b<blocks){int bi=row*blocks+b;float d=scale_at(bi);int v=int(qbyte(bi*32+sub));if(v>=128)v-=256;sum+=d*float(v)*x[b*32+sub];}}sum=subgroupAdd(sum);if(subgroupElect())o[pc.out_offset+row]=sum+(pc.has_bias!=0?bias[row]:0.0);}
)GLSL";

static const char* g_gguf_f32_matvec = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer X{float x[];};
layout(set=0,binding=2) readonly buffer W{float w[];};
layout(set=0,binding=3) readonly buffer B{float bias[];};
layout(push_constant) uniform PC{int k;int n;int has_bias;int out_offset;}pc;
void main(){int row=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID);if(row>=pc.n)return;int lane=int(gl_SubgroupInvocationID);float sum=0.0;int base=row*pc.k;for(int c=lane;c<pc.k;c+=int(gl_SubgroupSize))sum+=w[base+c]*x[c];sum=subgroupAdd(sum);if(subgroupElect())o[pc.out_offset+row]=sum+(pc.has_bias!=0?bias[row]:0.0);}
)GLSL";

// Router-specialized F32 matvec.  GPT-OSS has only 32 router rows and k=2880,
// so make every subgroup own one expert and consume four floats per lane/load.
// Unlike the previous fused router, workgroups can spread across CUs.
static const char* g_router_f32_vec4 = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
// One workgroup per expert row.  With 32 GPT-OSS router rows this exposes
// all rows independently to the scheduler instead of packing 8 rows into
// each wave32 workgroup and leaving most CUs idle on this tiny matvec.
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer X{vec4 x4[];};
layout(set=0,binding=2) readonly buffer W{vec4 w4[];};
layout(set=0,binding=3) readonly buffer B{float bias[];};
layout(push_constant) uniform PC{int k;int n;int has_bias;int out_offset;}pc;
shared float partial[8];
void main(){
    int row=int(gl_WorkGroupID.x);
    if(row>=pc.n)return;
    int lid=int(gl_LocalInvocationID.x);
    int lane=int(gl_SubgroupInvocationID);
    int k4=pc.k>>2;
    int base=row*k4;
    vec4 acc=vec4(0.0);
    for(int c=lid;c<k4;c+=256)acc+=w4[base+c]*x4[c];
    float sum=acc.x+acc.y+acc.z+acc.w;
    sum=subgroupAdd(sum);
    if(subgroupElect())partial[gl_SubgroupID]=sum;
    barrier();
    if(gl_SubgroupID==0){
        float v=(lane<int(gl_NumSubgroups))?partial[lane]:0.0;
        v=subgroupAdd(v);
        if(lane==0)o[pc.out_offset+row]=v+(pc.has_bias!=0?bias[row]:0.0);
    }
}
)GLSL";

static const char* g_gguf_q4_expert_swiglu = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer X{float x[];};
layout(set=0,binding=2) readonly buffer GQ{uint gq[];};
layout(set=0,binding=3) readonly buffer GS{uint gs[];};
layout(set=0,binding=4) readonly buffer GB{float gb[];};
layout(set=0,binding=5) readonly buffer UQ{uint uq[];};
layout(set=0,binding=6) readonly buffer US{uint us[];};
layout(set=0,binding=7) readonly buffer UB{float ub[];};
layout(set=0,binding=8) readonly buffer IDS{int ids[];};
layout(push_constant) uniform PC{int rows;int cols;int groups;int slots;int input_stride;int output_stride;float limit;float alpha;}pc;
float ds_g(int i){vec2 h=unpackHalf2x16(gs[i>>1]);return((i&1)==0)?h.x:h.y;}
float ds_u(int i){vec2 h=unpackHalf2x16(us[i>>1]);return((i&1)==0)?h.x:h.y;}
void main(){
    int slot=int(gl_WorkGroupID.y);if(slot>=pc.slots)return;
    int expert=ids[slot];
    int row=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID);if(row>=pc.rows)return;
    int lane=int(gl_SubgroupInvocationID),block_lane=lane>>2,word=lane&3;
    int groups_per_wave=int(gl_SubgroupSize)>>2;
    float a=0.0,b=0.0;
    for(int g0=0;g0<pc.groups;g0+=groups_per_wave){
        int g=g0+block_lane;
        if(g<pc.groups){
            int bi=(expert*pc.rows+row)*pc.groups+g;
            float dg=ds_g(bi),du=ds_u(bi);
            uint zg=gq[bi*4+word],zu=uq[bi*4+word];
            int xbase=g*32+word*4;
            for(int j=0;j<4;j++){
                uint qg=(zg>>uint(j*8))&255u,qu=(zu>>uint(j*8))&255u;
                int xi=xbase+j;
                a+=dg*(float(int(qg&15u)-8)*x[xi]+float(int(qg>>4)-8)*x[xi+16]);
                b+=du*(float(int(qu&15u)-8)*x[xi]+float(int(qu>>4)-8)*x[xi+16]);
            }
        }
    }
    a=subgroupAdd(a);b=subgroupAdd(b);
    if(subgroupElect()){
        int oi=expert*pc.rows+row;
        float gate=min(a+gb[oi],pc.limit);
        float lin=clamp(b+ub[oi],-pc.limit,pc.limit);
        float silu=gate/(1.0+exp(-pc.alpha*gate));
        o[slot*pc.output_stride+row]=silu*(lin+1.0);
    }
}
)GLSL";

static const char* g_gguf_q4_expert_reduce = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer X{float x[];};
layout(set=0,binding=2) readonly buffer Q{uint q[];};
layout(set=0,binding=3) readonly buffer S{uint sc[];};
layout(set=0,binding=4) readonly buffer B{float bias[];};
layout(set=0,binding=5) readonly buffer IDS{int ids[];};
layout(set=0,binding=6) readonly buffer RW{float route_w[];};
layout(push_constant) uniform PC{int rows;int cols;int groups;int slots;int input_stride;int output_stride;}pc;
shared float part[8];
float ds(int i){vec2 h=unpackHalf2x16(sc[i>>1]);return((i&1)==0)?h.x:h.y;}
void main(){
    int nsg=int(gl_NumSubgroups),rpw=nsg/pc.slots;if(rpw<1)return;
    int sg=int(gl_SubgroupID),ri=sg/pc.slots,slot=sg-ri*pc.slots;
    int row=int(gl_WorkGroupID.x)*rpw+ri;if(row>=pc.rows)return;
    int expert=ids[slot],lane=int(gl_SubgroupInvocationID),block_lane=lane>>2,word=lane&3;
    int groups_per_wave=int(gl_SubgroupSize)>>2;
    float sum=0.0;
    for(int g0=0;g0<pc.groups;g0+=groups_per_wave){
        int g=g0+block_lane;
        if(g<pc.groups){
            int bi=(expert*pc.rows+row)*pc.groups+g;
            float d=ds(bi);
            uint z=q[bi*4+word];
            int xbase=slot*pc.input_stride+g*32+word*4;
            for(int j=0;j<4;j++){
                uint qb=(z>>uint(j*8))&255u;
                int xi=xbase+j;
                sum+=d*(float(int(qb&15u)-8)*x[xi]+float(int(qb>>4)-8)*x[xi+16]);
            }
        }
    }
    sum=subgroupAdd(sum);
    if(subgroupElect())part[sg]=(sum+bias[expert*pc.rows+row])*route_w[slot];
    barrier();
    if(subgroupElect()&&slot==0){float v=0.0;int base=ri*pc.slots;for(int j=0;j<pc.slots;j++)v+=part[base+j];o[row]=v;}
}
)GLSL";

static const char* g_gguf_mxfp4_swiglu = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer X{float x[];};
layout(set=0,binding=2) readonly buffer GQ{uint gq[];};
layout(set=0,binding=3) readonly buffer GS{uint gs[];};
layout(set=0,binding=4) readonly buffer GB{float gb[];};
layout(set=0,binding=5) readonly buffer UQ{uint uq[];};
layout(set=0,binding=6) readonly buffer US{uint us[];};
layout(set=0,binding=7) readonly buffer UB{float ub[];};
layout(set=0,binding=8) readonly buffer IDS{int ids[];};
layout(push_constant) uniform PC{int rows;int cols;int groups;int slots;int input_stride;int output_stride;float limit;float alpha;}pc;
uint qb_g(int i){uint z=gq[i>>2];return(z>>uint((i&3)*8))&255u;}uint qb_u(int i){uint z=uq[i>>2];return(z>>uint((i&3)*8))&255u;}uint sb_g(int i){uint z=gs[i>>2];return(z>>uint((i&3)*8))&255u;}uint sb_u(int i){uint z=us[i>>2];return(z>>uint((i&3)*8))&255u;}
float fp4(uint q){const float lut[16]=float[](0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,-0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0);return lut[q&15u];}float e8(uint e){if(e==0u)return uintBitsToFloat(0x00400000u);return uintBitsToFloat(e<<23);}
void main(){int slot=int(gl_WorkGroupID.y);if(slot>=pc.slots)return;int expert=ids[slot],row=int(gl_WorkGroupID.x)*int(gl_NumSubgroups)+int(gl_SubgroupID);if(row>=pc.rows)return;int lane=int(gl_SubgroupInvocationID),seg=lane>>4,sub=lane&15,segments=int(gl_SubgroupSize)>>4;float a=0.0,b=0.0;for(int g0=0;g0<pc.groups;g0+=segments){int g=g0+seg;if(g<pc.groups){int bi=(expert*pc.rows+row)*pc.groups+g;float dg=e8(sb_g(bi)),du=e8(sb_u(bi));uint qg=qb_g(bi*16+sub),qu=qb_u(bi*16+sub);int xi=g*32+sub;a+=dg*(fp4(qg&15u)*x[xi]+fp4(qg>>4)*x[xi+16]);b+=du*(fp4(qu&15u)*x[xi]+fp4(qu>>4)*x[xi+16]);}}a=subgroupAdd(a);b=subgroupAdd(b);if(subgroupElect()){int bi=expert*pc.rows+row;float gate=min(a+gb[bi],pc.limit),lin=clamp(b+ub[bi],-pc.limit,pc.limit),silu=gate/(1.0+exp(-pc.alpha*gate));o[slot*pc.output_stride+row]=silu*(lin+1.0);}}
)GLSL";

static const char* g_gguf_mxfp4_reduce = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
layout(local_size_x=256) in;
layout(set=0,binding=0) writeonly buffer O{float o[];};
layout(set=0,binding=1) readonly buffer X{float x[];};
layout(set=0,binding=2) readonly buffer Q{uint q[];};
layout(set=0,binding=3) readonly buffer S{uint sc[];};
layout(set=0,binding=4) readonly buffer B{float bias[];};
layout(set=0,binding=5) readonly buffer IDS{int ids[];};
layout(set=0,binding=6) readonly buffer RW{float route_w[];};
layout(push_constant) uniform PC{int rows;int cols;int groups;int slots;int input_stride;int output_stride;}pc;
shared float part[8];uint qb(int i){uint z=q[i>>2];return(z>>uint((i&3)*8))&255u;}uint sb(int i){uint z=sc[i>>2];return(z>>uint((i&3)*8))&255u;}float fp4(uint qv){const float lut[16]=float[](0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,-0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0);return lut[qv&15u];}float e8(uint e){if(e==0u)return uintBitsToFloat(0x00400000u);return uintBitsToFloat(e<<23);}
void main(){int nsg=int(gl_NumSubgroups),rpw=nsg/pc.slots;if(rpw<1)return;int sg=int(gl_SubgroupID),ri=sg/pc.slots,slot=sg-ri*pc.slots,row=int(gl_WorkGroupID.x)*rpw+ri;if(row>=pc.rows)return;int expert=ids[slot],lane=int(gl_SubgroupInvocationID),seg=lane>>4,sub=lane&15,segments=int(gl_SubgroupSize)>>4;float sum=0.0;for(int g0=0;g0<pc.groups;g0+=segments){int g=g0+seg;if(g<pc.groups){int bi=(expert*pc.rows+row)*pc.groups+g;float d=e8(sb(bi));uint qv=qb(bi*16+sub);int xi=slot*pc.input_stride+g*32+sub;sum+=d*(fp4(qv&15u)*x[xi]+fp4(qv>>4)*x[xi+16]);}}sum=subgroupAdd(sum);if(subgroupElect())part[sg]=(sum+bias[expert*pc.rows+row])*route_w[slot];barrier();if(subgroupElect()&&slot==0){float v=0.0;int base=ri*pc.slots;for(int j=0;j<pc.slots;j++)v+=part[base+j];o[row]=v;}}
)GLSL";

// -----------------------------------------------------------------------------
// GGUF V2/V3 reader (single-file model). Only scalar metadata is retained; large
// tokenizer arrays are skipped because the existing exact Harmony tokenizer.json
// path remains available via --tokenizer.

struct MappedFile {
    fs::path path; int fd=-1; size_t size=0; uint8_t* map=nullptr;
    MappedFile()=default; MappedFile(const MappedFile&)=delete; MappedFile& operator=(const MappedFile&)=delete;
    ~MappedFile(){if(map&&map!=MAP_FAILED)munmap(map,size);if(fd>=0)close(fd);}
    void open_ro(const fs::path& p){path=p;fd=::open(p.c_str(),O_RDONLY);if(fd<0)throw std::runtime_error("cannot open "+p.string());struct stat st{};if(fstat(fd,&st))throw std::runtime_error("fstat failed");size=(size_t)st.st_size;map=(uint8_t*)mmap(nullptr,size,PROT_READ,MAP_SHARED,fd,0);if(map==MAP_FAILED)throw std::runtime_error("mmap failed: "+p.string());}
};

enum : uint32_t { GGUF_F32=0, GGUF_F16=1, GGUF_Q4_0=2, GGUF_Q8_0=8, GGUF_BF16=30, GGUF_MXFP4=39 };
enum : uint32_t { GV_U8=0,GV_I8=1,GV_U16=2,GV_I16=3,GV_U32=4,GV_I32=5,GV_F32=6,GV_BOOL=7,GV_STRING=8,GV_ARRAY=9,GV_U64=10,GV_I64=11,GV_F64=12 };

static const char* ggml_type_name(uint32_t t){switch(t){case GGUF_F32:return"F32";case GGUF_F16:return"F16";case GGUF_Q4_0:return"Q4_0";case GGUF_Q8_0:return"Q8_0";case GGUF_BF16:return"BF16";case GGUF_MXFP4:return"MXFP4";default:return"unsupported";}}

struct GGScalar{enum Kind{NONE,INT,FLOAT,STRING,STRING_ARRAY}kind=NONE;int64_t i=0;double f=0.0;std::string s;std::vector<std::string> sa;};
struct GTensor{
    std::string name;std::vector<uint64_t> ne;uint32_t type=UINT32_MAX;uint64_t rel_offset=0;size_t abs_begin=0,nbytes=0;const MappedFile* file=nullptr;
    const uint8_t* data()const{return file->map+abs_begin;} size_t nelem()const{size_t n=1;for(uint64_t d:ne)n*=size_t(d);return n;}
};

class GGUFFile{
    MappedFile mf_;
    struct Reader{
        const uint8_t* p;const uint8_t* e;
        void need(size_t n){if((size_t)(e-p)<n)throw std::runtime_error("truncated GGUF");}
        template<class T>T get(){need(sizeof(T));T v;memcpy(&v,p,sizeof(T));p+=sizeof(T);return v;}
        std::string str(){uint64_t n=get<uint64_t>();need((size_t)n);std::string s((const char*)p,(size_t)n);p+=n;return s;} void skip_str(){uint64_t n=get<uint64_t>();need((size_t)n);p+=n;}
    };
    static void skip_value(Reader& r,uint32_t t){
        switch(t){
            case GV_U8:case GV_I8:case GV_BOOL:r.need(1);r.p+=1;break;
            case GV_U16:case GV_I16:r.need(2);r.p+=2;break;
            case GV_U32:case GV_I32:case GV_F32:r.need(4);r.p+=4;break;
            case GV_U64:case GV_I64:case GV_F64:r.need(8);r.p+=8;break;
            case GV_STRING:r.skip_str();break;
            case GV_ARRAY:{uint32_t et=r.get<uint32_t>();uint64_t n=r.get<uint64_t>();for(uint64_t i=0;i<n;i++)skip_value(r,et);break;}
            default:throw std::runtime_error("unknown GGUF metadata value type "+std::to_string(t));
        }
    }
    static GGScalar read_value(Reader& r,uint32_t t,const std::string& key){GGScalar v;switch(t){
        case GV_U8:v.kind=GGScalar::INT;v.i=r.get<uint8_t>();break;case GV_I8:v.kind=GGScalar::INT;v.i=r.get<int8_t>();break;
        case GV_U16:v.kind=GGScalar::INT;v.i=r.get<uint16_t>();break;case GV_I16:v.kind=GGScalar::INT;v.i=r.get<int16_t>();break;
        case GV_U32:v.kind=GGScalar::INT;v.i=r.get<uint32_t>();break;case GV_I32:v.kind=GGScalar::INT;v.i=r.get<int32_t>();break;
        case GV_U64:v.kind=GGScalar::INT;v.i=(int64_t)r.get<uint64_t>();break;case GV_I64:v.kind=GGScalar::INT;v.i=r.get<int64_t>();break;
        case GV_BOOL:v.kind=GGScalar::INT;v.i=r.get<uint8_t>()?1:0;break;
        case GV_F32:v.kind=GGScalar::FLOAT;v.f=r.get<float>();break;case GV_F64:v.kind=GGScalar::FLOAT;v.f=r.get<double>();break;
        case GV_STRING:v.kind=GGScalar::STRING;v.s=r.str();break;
        case GV_ARRAY:{
            uint32_t et=r.get<uint32_t>();uint64_t n=r.get<uint64_t>();
            const bool keep=(key=="tokenizer.ggml.tokens"||key=="tokenizer.ggml.merges")&&et==GV_STRING;
            if(keep){v.kind=GGScalar::STRING_ARRAY;v.sa.reserve((size_t)n);for(uint64_t i=0;i<n;i++)v.sa.push_back(r.str());}
            else for(uint64_t i=0;i<n;i++)skip_value(r,et);
            break;
        }
        default:skip_value(r,t);break;
    }return v;}
    static size_t tensor_bytes(uint32_t type,size_t n){switch(type){case GGUF_F32:return n*4;case GGUF_F16:case GGUF_BF16:return n*2;case GGUF_Q4_0:if(n%32)throw std::runtime_error("Q4_0 element count not divisible by 32");return(n/32)*18;case GGUF_Q8_0:if(n%32)throw std::runtime_error("Q8_0 element count not divisible by 32");return(n/32)*34;case GGUF_MXFP4:if(n%32)throw std::runtime_error("MXFP4 element count not divisible by 32");return(n/32)*17;default:throw std::runtime_error("unsupported GGML tensor type "+std::to_string(type));}}
public:
    uint32_t version=0,alignment=32;std::unordered_map<std::string,GGScalar> meta;std::unordered_map<std::string,GTensor> tensors;
    void load(const fs::path& p){
        if(!fs::is_regular_file(p)||p.extension()!=".gguf")throw std::runtime_error("-m must point to a single .gguf file");mf_.open_ro(p);Reader r{mf_.map,mf_.map+mf_.size};
        r.need(4);if(memcmp(r.p,"GGUF",4)!=0)throw std::runtime_error("not a GGUF file");r.p+=4;version=r.get<uint32_t>();if(version<2||version>3)throw std::runtime_error("GGUF version "+std::to_string(version)+" is not supported");
        uint64_t nt=r.get<uint64_t>(),nkv=r.get<uint64_t>();
        for(uint64_t i=0;i<nkv;i++){std::string k=r.str();uint32_t t=r.get<uint32_t>();GGScalar v=read_value(r,t,k);if(v.kind!=GGScalar::NONE)meta.emplace(std::move(k),std::move(v));}
        auto ai=meta.find("general.alignment");if(ai!=meta.end()&&ai->second.kind==GGScalar::INT)alignment=(uint32_t)ai->second.i;if(alignment==0||(alignment&(alignment-1)))throw std::runtime_error("invalid GGUF alignment");
        std::vector<GTensor> tmp;tmp.reserve((size_t)nt);
        for(uint64_t i=0;i<nt;i++){GTensor t;t.name=r.str();uint32_t nd=r.get<uint32_t>();if(nd==0||nd>4)throw std::runtime_error("unsupported tensor rank for "+t.name);for(uint32_t d=0;d<nd;d++)t.ne.push_back(r.get<uint64_t>());t.type=r.get<uint32_t>();t.rel_offset=r.get<uint64_t>();t.file=&mf_;tmp.push_back(std::move(t));}
        size_t header=(size_t)(r.p-mf_.map);size_t data0=(header+alignment-1)&~(size_t)(alignment-1);
        for(auto& t:tmp){t.nbytes=tensor_bytes(t.type,t.nelem());t.abs_begin=data0+(size_t)t.rel_offset;if(t.abs_begin+t.nbytes>mf_.size)throw std::runtime_error("tensor out of GGUF file: "+t.name);tensors.emplace(t.name,std::move(t));}
        auto sc=meta.find("split.count");if(sc!=meta.end()&&sc->second.kind==GGScalar::INT&&sc->second.i>1)throw std::runtime_error("split GGUF shards are not supported by this build yet; use a single-file GGUF");
        fprintf(stderr,"Mapped GGUF %s: v%u, %zu tensors, %.2f GiB\n",p.filename().c_str(),version,tensors.size(),double(mf_.size)/(1024.0*1024.0*1024.0));
    }
    bool has(const std::string& n)const{return tensors.find(n)!=tensors.end();}
    const GTensor& get(const std::string& n)const{auto it=tensors.find(n);if(it==tensors.end())throw std::runtime_error("missing GGUF tensor: "+n);return it->second;}
    int64_t mi(const std::string& k,int64_t d)const{auto it=meta.find(k);if(it==meta.end())return d;if(it->second.kind==GGScalar::INT)return it->second.i;if(it->second.kind==GGScalar::FLOAT)return(int64_t)llround(it->second.f);return d;}
    double mf(const std::string& k,double d)const{auto it=meta.find(k);if(it==meta.end())return d;if(it->second.kind==GGScalar::FLOAT)return it->second.f;if(it->second.kind==GGScalar::INT)return(double)it->second.i;return d;}
    std::string ms(const std::string& k,const std::string& d={})const{auto it=meta.find(k);return it!=meta.end()&&it->second.kind==GGScalar::STRING?it->second.s:d;}
    const std::vector<std::string>& msa(const std::string& k)const{auto it=meta.find(k);if(it==meta.end()||it->second.kind!=GGScalar::STRING_ARRAY)throw std::runtime_error("GGUF metadata string array missing: "+k);return it->second.sa;}
 };

void HarmonyTokenizer::load_gguf(const GGUFFile& gguf) {
    init_byte_unicode();
    const std::string model=gguf.ms("tokenizer.ggml.model");
    const std::string pre=gguf.ms("tokenizer.ggml.pre");
    if(!model.empty()&&model!="gpt2")throw std::runtime_error("GGUF tokenizer.ggml.model is '"+model+"', expected gpt2");
    if(!pre.empty()&&pre!="gpt-4o")throw std::runtime_error("GGUF tokenizer.ggml.pre is '"+pre+"', expected gpt-4o for GPT-OSS");

    const auto& tokens=gguf.msa("tokenizer.ggml.tokens");
    const auto& merges=gguf.msa("tokenizer.ggml.merges");
    if(tokens.empty()||merges.empty())throw std::runtime_error("GGUF does not contain the GPT-OSS tokenizer arrays; use --tokenizer tokenizer.json as an override");

    vocab_=tokens;
    vocab_map_.reserve(vocab_.size()*2);
    for(size_t id=0;id<vocab_.size();++id){
        vocab_map_.emplace(vocab_[id],(int)id);
        const std::string& t=vocab_[id];
        // GPT-OSS Harmony control tokens are stored literally in the GGUF vocabulary.
        if(t.size()>=4&&t.rfind("<|",0)==0&&t.compare(t.size()-2,2,"|>")==0){
            specials_[t]=(int)id;
            special_by_id_[(int)id]=t;
        }
    }

    pair_rank_.reserve(merges.size()*2);
    rank_merged_.reserve(merges.size());
    for(size_t r=0;r<merges.size();++r){
        const std::string& m=merges[r];
        size_t sp=m.find(' ');
        if(sp==std::string::npos)continue;
        std::string l=m.substr(0,sp),rr=m.substr(sp+1);
        auto a=vocab_map_.find(l),b=vocab_map_.find(rr),c=vocab_map_.find(l+rr);
        if(a!=vocab_map_.end()&&b!=vocab_map_.end()&&c!=vocab_map_.end()){
            pair_rank_[key(a->second,b->second)]=(int)r;
            rank_merged_[(int)r]=c->second;
        }
    }

    const char* pat = R"PCRE([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)PCRE";
    int ec=0;PCRE2_SIZE eo=0;
    regex_=pcre2_compile((PCRE2_SPTR)pat,PCRE2_ZERO_TERMINATED,PCRE2_UTF|PCRE2_UCP,&ec,&eo,nullptr);
    if(!regex_)throw std::runtime_error("PCRE2 failed compiling o200k pattern");

    const char* required[]={"<|endoftext|>","<|return|>","<|channel|>","<|start|>","<|end|>","<|message|>"};
    for(const char* q:required)if(!specials_.count(q))throw std::runtime_error(std::string("Harmony special token missing from GGUF tokenizer: ")+q);
    fprintf(stderr,"Tokenizer from GGUF: %zu ids, %zu merges, %zu special tokens%s%s\n",
            vocab_.size(),pair_rank_.size(),specials_.size(),pre.empty()?"":"; pre=",pre.empty()?"":pre.c_str());
}

static float fp16_to_f32(uint16_t h){uint32_t sign=(h>>15)&1,exp=(h>>10)&31,mant=h&1023,f;if(exp==0){if(mant==0)f=sign<<31;else{int e=-1;do{e++;mant<<=1;}while(!(mant&0x400));mant&=0x3ff;f=(sign<<31)|((uint32_t)(127-15-e)<<23)|(mant<<13);}}else if(exp==31)f=(sign<<31)|(0xff<<23)|(mant<<13);else f=(sign<<31)|((exp+112)<<23)|(mant<<13);float x;memcpy(&x,&f,4);return x;}
static float bf16_to_f32(uint16_t b){uint32_t u=(uint32_t)b<<16;float x;memcpy(&x,&u,4);return x;}

static std::vector<float> tensor_to_f32(const GTensor& t){size_t n=t.nelem();std::vector<float> o(n);if(t.type==GGUF_F32){memcpy(o.data(),t.data(),n*4);}else if(t.type==GGUF_F16){auto p=(const uint16_t*)t.data();for(size_t i=0;i<n;i++)o[i]=fp16_to_f32(p[i]);}else if(t.type==GGUF_BF16){auto p=(const uint16_t*)t.data();for(size_t i=0;i<n;i++)o[i]=bf16_to_f32(p[i]);}else throw std::runtime_error("expected F32/F16/BF16 vector: "+t.name+" got "+ggml_type_name(t.type));return o;}

static VulkanBuffer upload_bytes_chunked(VulkanCompute& vk,const void* src,size_t bytes,const char* label){
    VulkanBuffer dst=vk.create_device_buffer(bytes);const size_t CHUNK=64ull<<20;size_t cap=std::min(CHUNK,std::max<size_t>(bytes,4));VulkanBuffer st=vk.create_host_buffer(cap);size_t off=0;while(off<bytes){size_t n=std::min((size_t)st.size,bytes-off);memcpy(st.mapped,(const uint8_t*)src+off,n);vk.upload_staging_buffer(dst,st,n,off);off+=n;if(bytes>CHUNK){fprintf(stderr,"\rUploading %-38s %5.1f%%",label,100.0*double(off)/double(bytes));fflush(stderr);}}if(bytes>CHUNK)fprintf(stderr,"\rUploading %-38s done        \n",label);vk.destroy_buffer(st);return dst;
}
static VulkanBuffer upload_f32_vec(VulkanCompute& vk,const GTensor& t){auto v=tensor_to_f32(t);return upload_bytes_chunked(vk,v.data(),v.size()*4,t.name.c_str());}

struct GptConfig{
    int layers=24,experts=32,topk=4,vocab=201088,hidden=2880,intermediate=2880,head_dim=64,q_heads=64,kv_heads=8,sliding=128,max_ctx=131072,initial_ctx=4096;float rope_theta=150000.f,rope_factor=32.f,ntk_alpha=1.f,ntk_beta=32.f,swiglu_limit=7.f,eps=1e-5f;
};
static GptConfig load_config(const GGUFFile& g){GptConfig c;std::string arch=g.ms("general.architecture");if(!arch.empty()&&arch!="gpt-oss")throw std::runtime_error("GGUF architecture is "+arch+", expected gpt-oss");c.layers=(int)g.mi("gpt-oss.block_count",24);c.experts=(int)g.mi("gpt-oss.expert_count",32);c.topk=(int)g.mi("gpt-oss.expert_used_count",4);c.hidden=(int)g.mi("gpt-oss.embedding_length",2880);c.intermediate=(int)g.mi("gpt-oss.expert_feed_forward_length",g.mi("gpt-oss.feed_forward_length",2880));c.q_heads=(int)g.mi("gpt-oss.attention.head_count",64);c.kv_heads=(int)g.mi("gpt-oss.attention.head_count_kv",8);c.head_dim=(int)g.mi("gpt-oss.attention.key_length",64);c.sliding=(int)g.mi("gpt-oss.attention.sliding_window",128);c.max_ctx=(int)g.mi("gpt-oss.context_length",131072);c.initial_ctx=(int)g.mi("gpt-oss.rope.scaling.original_context_length",4096);c.rope_theta=(float)g.mf("gpt-oss.rope.freq_base",150000.0);c.rope_factor=(float)g.mf("gpt-oss.rope.scaling.factor",32.0);c.ntk_alpha=(float)g.mf("gpt-oss.rope.scaling.yarn_beta_slow",1.0);c.ntk_beta=(float)g.mf("gpt-oss.rope.scaling.yarn_beta_fast",32.0);c.eps=(float)g.mf("gpt-oss.attention.layer_norm_rms_epsilon",1e-5);const auto& e=g.get("token_embd.weight");if(e.ne.size()!=2)throw std::runtime_error("token_embd.weight must be 2D");c.vocab=(int)e.ne[1];if(c.hidden!=2880||c.intermediate!=2880||c.head_dim!=64||c.q_heads!=64||c.kv_heads!=8||c.topk!=4)throw std::runtime_error("this kernel set targets released GPT-OSS hidden/head/intermediate/top-k layout");return c;}

enum class MatKind{Q4,Q8,F32};
struct DMat{VulkanBuffer b,scale;int rows=0,cols=0;MatKind kind=MatKind::Q4;};
static DMat upload_mat(VulkanCompute& vk,const GTensor& t){if(t.ne.size()!=2)throw std::runtime_error("expected 2D matrix: "+t.name);DMat m;m.cols=(int)t.ne[0];m.rows=(int)t.ne[1];if(t.type==GGUF_F32){m.kind=MatKind::F32;m.b=upload_bytes_chunked(vk,t.data(),t.nbytes,t.name.c_str());return m;}if(t.type!=GGUF_Q4_0&&t.type!=GGUF_Q8_0)throw std::runtime_error("matrix "+t.name+" must be Q4_0/Q8_0/F32, got "+ggml_type_name(t.type));if(m.cols%32)throw std::runtime_error("quantized matrix cols must be divisible by 32: "+t.name);size_t nb=t.nelem()/32;std::vector<uint16_t> sc(nb);if(t.type==GGUF_Q4_0){m.kind=MatKind::Q4;std::vector<uint8_t> q(nb*16);for(size_t i=0;i<nb;i++){memcpy(&sc[i],t.data()+i*18,2);memcpy(q.data()+i*16,t.data()+i*18+2,16);}m.b=upload_bytes_chunked(vk,q.data(),q.size(),(t.name+".q4").c_str());m.scale=upload_bytes_chunked(vk,sc.data(),sc.size()*2,(t.name+".scale").c_str());}else{m.kind=MatKind::Q8;std::vector<uint8_t> q(nb*32);for(size_t i=0;i<nb;i++){memcpy(&sc[i],t.data()+i*34,2);memcpy(q.data()+i*32,t.data()+i*34+2,32);}m.b=upload_bytes_chunked(vk,q.data(),q.size(),(t.name+".q8").c_str());m.scale=upload_bytes_chunked(vk,sc.data(),sc.size()*2,(t.name+".scale").c_str());}return m;}

enum class ExpertKind{Q4,MXFP4};
struct ExpertMat{VulkanBuffer b,scale;int experts=0,rows=0,cols=0,groups=0;ExpertKind kind=ExpertKind::Q4;};
static ExpertMat upload_expert(VulkanCompute& vk,const GTensor& t,const GptConfig& c){
    if(t.ne.size()!=3)throw std::runtime_error("expert tensor must be 3D: "+t.name);
    if(t.type!=GGUF_Q4_0&&t.type!=GGUF_MXFP4)throw std::runtime_error("expert tensor must be Q4_0 or MXFP4: "+t.name+" got "+ggml_type_name(t.type));
    ExpertMat e;e.cols=(int)t.ne[0];e.rows=(int)t.ne[1];e.experts=(int)t.ne[2];
    if(e.cols%32)throw std::runtime_error("expert cols must be divisible by 32: "+t.name);
    e.groups=e.cols/32;if(e.experts!=c.experts)throw std::runtime_error("expert count mismatch: "+t.name);
    size_t nb=t.nelem()/32;
    if(t.type==GGUF_Q4_0){
        e.kind=ExpertKind::Q4;std::vector<uint8_t> q(nb*16);std::vector<uint16_t> sc(nb);
        for(size_t i=0;i<nb;i++){memcpy(&sc[i],t.data()+i*18,2);memcpy(q.data()+i*16,t.data()+i*18+2,16);}
        e.b=upload_bytes_chunked(vk,q.data(),q.size(),(t.name+".q4").c_str());
        e.scale=upload_bytes_chunked(vk,sc.data(),sc.size()*2,(t.name+".scale").c_str());
    }else{
        e.kind=ExpertKind::MXFP4;std::vector<uint8_t> q(nb*16),sc(nb);
        for(size_t i=0;i<nb;i++){sc[i]=t.data()[i*17];memcpy(q.data()+i*16,t.data()+i*17+1,16);}
        e.b=upload_bytes_chunked(vk,q.data(),q.size(),(t.name+".fp4").c_str());
        e.scale=upload_bytes_chunked(vk,sc.data(),sc.size(),(t.name+".e8m0").c_str());
    }
    return e;
}

struct LayerGPU{VulkanBuffer attn_norm,q_bias,k_bias,v_bias,sinks,out_bias,mlp_norm,gate_bias,gate_exp_bias,up_exp_bias,down_exp_bias;DMat q,k,v,out,gate;ExpertMat gate_exp,up_exp,down_exp;};
struct Pipelines{VulkanCompute::Pipeline embed_q4,embed_q8,embed_f32,rms,add,add_rms,mv_q4,mv_q8,mv_f32,router_f32_vec4,qkv_cache,attn_legacy,attn_fast,add_rms_router_f32,topk,q4_swiglu,q4_reduce,mx_swiglu,mx_reduce,gumbel,argmax_stage1,argmax_stage2;};
struct StateGPU{VulkanBuffer x,norm,qkv,q,attn,tmp,router,route_ids,route_w,mlp_act,mlp_out,kcache,vcache,rope_cos,rope_sin,logits,out_token,argmax_vals,argmax_ids,dummy,boundary_in,boundary_out;};
struct DeviceShard{int device_index=0,layer_begin=0,layer_end=0;std::unique_ptr<VulkanCompute> vk;Pipelines p;std::vector<LayerGPU> layers;StateGPU s;DMat embedding,unembedding;VulkanBuffer final_norm;};
struct TokenProfile {
    struct GpuSample { int device=0, layer_begin=0, layer_end=0; double wall_us=0.0; std::vector<std::pair<std::string,double>> events; };
    int ordinal=0, pos=0; double total_wall_us=0.0, cpu_memcpy_us=0.0; std::vector<GpuSample> gpu;
};
struct GptModel{GGUFFile gguf;GptConfig c;int ctx=4096;std::vector<std::unique_ptr<DeviceShard>> shards;bool profile=false,profile_detail=false;int profile_tokens=4;};

struct PC4{int a,b,c,d;};struct PCAdd{int n;float scale;int z0,z1;};struct PCRms{int n;float eps;int z0,z1;};struct PCMat{int k,n,has_bias,out_offset;};struct PCQKVCache{int pos,ctx,layer,qheads,kvheads,hd,rot_pairs,pad;};struct PCA{int pos,ctx,layer,qheads,kvheads,hd,sliding;float scale;};struct PCRmsRouter{int n,experts,topk;float eps;};struct PCMXAct{int rows,cols,groups,slots,input_stride,output_stride;float limit,alpha;};struct PCMX{int rows,cols,groups,slots,input_stride,output_stride;};struct PCGumbel{int n;float inv_temperature;uint32_t seed,pad;};

static uint32_t nsubgroups(const VulkanCompute& vk){uint32_t sg=vk.forceSubgroup32?32u:vk.subgroupProperties.subgroupSize;return std::max(1u,256u/sg);}static uint32_t row_groups(const VulkanCompute& vk,int rows){uint32_t r=nsubgroups(vk);return(rows+r-1)/r;}static uint32_t mx_reduce_groups(const VulkanCompute& vk,int rows,int slots){uint32_t r=std::max(1u,nsubgroups(vk)/(uint32_t)slots);return(rows+r-1)/r;}

static void make_pipelines(DeviceShard& d){auto& vk=*d.vk;uint32_t sg32=vk.forceSubgroup32?32u:0u;d.p.embed_q4=vk.create_pipeline(g_gguf_q4_embed,16,3);d.p.embed_q8=vk.create_pipeline(g_gguf_q8_embed,16,3);d.p.embed_f32=vk.create_pipeline(g_gguf_f32_embed,16,2);d.p.rms=vk.create_pipeline(g_rms,16,3,sg32);d.p.add=vk.create_pipeline(g_add,16,2);d.p.add_rms=vk.create_pipeline(g_add_rms,16,4,sg32);d.p.mv_q4=vk.create_pipeline(g_gguf_q4_matvec,16,5,sg32);d.p.mv_q8=vk.create_pipeline(g_gguf_q8_matvec,16,5,sg32);d.p.mv_f32=vk.create_pipeline(g_gguf_f32_matvec,16,4,sg32);d.p.router_f32_vec4=vk.create_pipeline(g_router_f32_vec4,16,4,sg32);d.p.qkv_cache=vk.create_pipeline(g_qkv_rope_cache,32,6);d.p.attn_legacy=vk.create_pipeline(g_attention_legacy,32,5);d.p.attn_fast=vk.create_pipeline(g_attention_fast,32,5);d.p.add_rms_router_f32=vk.create_pipeline(g_add_rms_router_f32,16,8,sg32);d.p.topk=vk.create_pipeline(g_topk,16,3);d.p.q4_swiglu=vk.create_pipeline(g_gguf_q4_expert_swiglu,32,9,sg32);d.p.q4_reduce=vk.create_pipeline(g_gguf_q4_expert_reduce,24,7,sg32);d.p.mx_swiglu=vk.create_pipeline(g_gguf_mxfp4_swiglu,32,9,sg32);d.p.mx_reduce=vk.create_pipeline(g_gguf_mxfp4_reduce,24,7,sg32);d.p.gumbel=vk.create_pipeline(g_gumbel_sample,16,2);d.p.argmax_stage1=vk.create_pipeline(g_argmax_stage1,16,3,sg32);d.p.argmax_stage2=vk.create_pipeline(g_argmax_stage2,16,3,sg32);}
static void barrier(DeviceShard& d,std::initializer_list<VulkanBuffer*> b){d.vk->compute_barrier(b);}static void rms(DeviceShard& d,VulkanBuffer& out,VulkanBuffer& x,VulkanBuffer& w,int n,float eps){PCRms pc{n,eps,0,0};d.vk->dispatch(d.p.rms,{&out,&x,&w},&pc,sizeof(pc),1,1,1);}static void add(DeviceShard& d,VulkanBuffer& x,VulkanBuffer& y,int n){PCAdd pc{n,1.0f,0,0};d.vk->dispatch(d.p.add,{&x,&y},&pc,sizeof(pc),(n+255)/256,1,1);}static void add_rms(DeviceShard& d,VulkanBuffer& x,VulkanBuffer& y,VulkanBuffer& w,VulkanBuffer& out,int n,float eps){PCRms pc{n,eps,0,0};d.vk->dispatch(d.p.add_rms,{&x,&y,&w,&out},&pc,sizeof(pc),1,1,1);}
static void mv(DeviceShard& d,const DMat& m,VulkanBuffer& x,VulkanBuffer& out,VulkanBuffer& bias,bool has_bias=true,int out_offset=0){PCMat pc{m.cols,m.rows,has_bias?1:0,out_offset};uint32_t gx=row_groups(*d.vk,m.rows);if(m.kind==MatKind::Q4)d.vk->dispatch(d.p.mv_q4,{&out,&x,const_cast<VulkanBuffer*>(&m.b),const_cast<VulkanBuffer*>(&m.scale),&bias},&pc,sizeof(pc),gx,1,1);else if(m.kind==MatKind::Q8)d.vk->dispatch(d.p.mv_q8,{&out,&x,const_cast<VulkanBuffer*>(&m.b),const_cast<VulkanBuffer*>(&m.scale),&bias},&pc,sizeof(pc),gx,1,1);else d.vk->dispatch(d.p.mv_f32,{&out,&x,const_cast<VulkanBuffer*>(&m.b),&bias},&pc,sizeof(pc),gx,1,1);}
static void router_f32(DeviceShard& d,const DMat& m,VulkanBuffer& x,VulkanBuffer& out,VulkanBuffer& bias){
    if(m.kind!=MatKind::F32 || (m.cols&3)!=0) { mv(d,m,x,out,bias,true); return; }
    PCMat pc{m.cols,m.rows,1,0};
    d.vk->dispatch(d.p.router_f32_vec4,{&out,&x,const_cast<VulkanBuffer*>(&m.b),&bias},&pc,sizeof(pc),(uint32_t)m.rows,1,1);
}

static void embed(DeviceShard& d,const DMat& m,int token,VulkanBuffer& out){PC4 pc{token,m.cols,0,0};uint32_t gx=(m.cols+255)/256;if(m.kind==MatKind::Q4)d.vk->dispatch(d.p.embed_q4,{&out,const_cast<VulkanBuffer*>(&m.b),const_cast<VulkanBuffer*>(&m.scale)},&pc,sizeof(pc),gx,1,1);else if(m.kind==MatKind::Q8)d.vk->dispatch(d.p.embed_q8,{&out,const_cast<VulkanBuffer*>(&m.b),const_cast<VulkanBuffer*>(&m.scale)},&pc,sizeof(pc),gx,1,1);else d.vk->dispatch(d.p.embed_f32,{&out,const_cast<VulkanBuffer*>(&m.b)},&pc,sizeof(pc),gx,1,1);}

static fs::path model_base_dir(const fs::path& model){return fs::is_directory(model)?model:model.parent_path();}

static std::vector<int> parse_csv_ints(const std::string& s,const char* label){std::vector<int> v;std::stringstream ss(s);std::string x;while(std::getline(ss,x,',')){if(x.empty())throw std::runtime_error(std::string("empty value in ")+label);v.push_back(std::stoi(x));}if(v.empty())throw std::runtime_error(std::string(label)+" cannot be empty");return v;}
static std::vector<int> default_split(int layers,int n){if(n<=0||n>layers)throw std::runtime_error("invalid GPU count for layer split");std::vector<int> a(n,layers/n);for(int i=0;i<layers%n;i++)a[i]++;return a;}
static void validate_matrix(const DMat& m,int rows,int cols,const std::string& name){if(m.rows!=rows||m.cols!=cols)throw std::runtime_error("shape mismatch for "+name+": got "+std::to_string(m.cols)+"x"+std::to_string(m.rows));}

static void load_layer(GptModel& m,DeviceShard& d,int gl){auto& g=m.gguf;auto& c=m.c;auto& vk=*d.vk;LayerGPU w;std::string b="blk."+std::to_string(gl)+".";fprintf(stderr,"[GPU %d] loading layer %d (%d/%d)\n",d.device_index,gl,gl-d.layer_begin+1,d.layer_end-d.layer_begin);
    w.attn_norm=upload_f32_vec(vk,g.get(b+"attn_norm.weight"));w.q=upload_mat(vk,g.get(b+"attn_q.weight"));w.k=upload_mat(vk,g.get(b+"attn_k.weight"));w.v=upload_mat(vk,g.get(b+"attn_v.weight"));w.q_bias=upload_f32_vec(vk,g.get(b+"attn_q.bias"));w.k_bias=upload_f32_vec(vk,g.get(b+"attn_k.bias"));w.v_bias=upload_f32_vec(vk,g.get(b+"attn_v.bias"));w.sinks=upload_f32_vec(vk,g.get(b+"attn_sinks.weight"));w.out=upload_mat(vk,g.get(b+"attn_output.weight"));w.out_bias=upload_f32_vec(vk,g.get(b+"attn_output.bias"));w.mlp_norm=upload_f32_vec(vk,g.get(b+"post_attention_norm.weight"));w.gate=upload_mat(vk,g.get(b+"ffn_gate_inp.weight"));w.gate_bias=upload_f32_vec(vk,g.get(b+"ffn_gate_inp.bias"));w.gate_exp=upload_expert(vk,g.get(b+"ffn_gate_exps.weight"),c);w.up_exp=upload_expert(vk,g.get(b+"ffn_up_exps.weight"),c);w.down_exp=upload_expert(vk,g.get(b+"ffn_down_exps.weight"),c);w.gate_exp_bias=upload_f32_vec(vk,g.get(b+"ffn_gate_exps.bias"));w.up_exp_bias=upload_f32_vec(vk,g.get(b+"ffn_up_exps.bias"));w.down_exp_bias=upload_f32_vec(vk,g.get(b+"ffn_down_exps.bias"));
    validate_matrix(w.q,c.q_heads*c.head_dim,c.hidden,b+"attn_q.weight");validate_matrix(w.k,c.kv_heads*c.head_dim,c.hidden,b+"attn_k.weight");validate_matrix(w.v,c.kv_heads*c.head_dim,c.hidden,b+"attn_v.weight");validate_matrix(w.out,c.hidden,c.q_heads*c.head_dim,b+"attn_output.weight");validate_matrix(w.gate,c.experts,c.hidden,b+"ffn_gate_inp.weight");if(w.gate_exp.rows!=c.intermediate||w.up_exp.rows!=c.intermediate||w.down_exp.rows!=c.hidden||w.gate_exp.cols!=c.hidden||w.up_exp.cols!=c.hidden||w.down_exp.cols!=c.intermediate)throw std::runtime_error("expert shape mismatch in "+b);if(w.gate_exp.kind!=w.up_exp.kind||w.gate_exp.kind!=w.down_exp.kind)throw std::runtime_error("mixed expert quantization types within "+b+" are not supported yet");fprintf(stderr,"[GPU %d] layer %d experts: %s\n",d.device_index,gl,w.gate_exp.kind==ExpertKind::Q4?"Q4_0":"MXFP4");d.layers.push_back(std::move(w));}

static void alloc_state(GptModel& m,DeviceShard& d){auto& c=m.c;auto& vk=*d.vk;auto& s=d.s;auto D=[&](size_t n){return vk.create_device_buffer(std::max<size_t>(4,n*4));};s.x=D(c.hidden);s.norm=D(c.hidden);s.qkv=D(c.q_heads*c.head_dim+2*c.kv_heads*c.head_dim);s.q=D(c.q_heads*c.head_dim);s.attn=D(c.q_heads*c.head_dim);s.tmp=D(c.hidden);s.router=D(c.experts);s.route_ids=vk.create_device_buffer(c.topk*4);s.route_w=D(c.topk);s.mlp_act=D((size_t)c.topk*c.intermediate);s.mlp_out=D(c.hidden);s.dummy=D(1);vk.clear_buffer(s.dummy);int local_layers=d.layer_end-d.layer_begin;size_t kv=(size_t)local_layers*m.ctx*c.kv_heads*c.head_dim;s.kcache=D(kv);s.vcache=D(kv);vk.clear_buffer(s.kcache);vk.clear_buffer(s.vcache);int rp=c.head_dim/2;std::vector<float> co((size_t)m.ctx*rp),si((size_t)m.ctx*rp),inv(rp);float concentration=1.0f;for(int i=0;i<rp;i++)inv[i]=1.0f/powf(c.rope_theta,float(2*i)/c.head_dim);if(c.rope_factor>1.0f){concentration=0.1f*logf(c.rope_factor)+1.0f;float low=rp*logf(c.initial_ctx/(c.ntk_beta*2.0f*3.14159265358979323846f))/logf(c.rope_theta);float high=rp*logf(c.initial_ctx/(c.ntk_alpha*2.0f*3.14159265358979323846f))/logf(c.rope_theta);for(int i=0;i<rp;i++){float extra=1.0f/powf(c.rope_theta,float(2*i)/c.head_dim),inter=extra/c.rope_factor,ramp=(i-low)/(high-low),mask=1.0f-std::max(0.0f,std::min(1.0f,ramp));inv[i]=inter*(1.0f-mask)+extra*mask;}}for(int p=0;p<m.ctx;p++)for(int i=0;i<rp;i++){float a=p*inv[i];co[(size_t)p*rp+i]=cosf(a)*concentration;si[(size_t)p*rp+i]=sinf(a)*concentration;}s.rope_cos=upload_bytes_chunked(vk,co.data(),co.size()*4,"rope.cos");s.rope_sin=upload_bytes_chunked(vk,si.data(),si.size()*4,"rope.sin");s.argmax_vals=D(256);s.argmax_ids=vk.create_device_buffer(256*4);s.boundary_in=vk.create_host_buffer(c.hidden*4);s.boundary_out=vk.create_host_buffer(c.hidden*4);fprintf(stderr,"[GPU %d] layers %d..%d, local KV %.1f MiB\n",d.device_index,d.layer_begin,d.layer_end-1,double(kv*8)/(1024*1024));}

static void load_model(GptModel& m,const fs::path& path,const std::vector<int>& devices,std::vector<int> split,int ctx){if(m.gguf.version==0)m.gguf.load(path);m.c=load_config(m.gguf);auto& c=m.c;if(split.empty())split=default_split(c.layers,(int)devices.size());if(split.size()!=devices.size())throw std::runtime_error("--layer-split count must match --devices count");int sum=0;for(int x:split){if(x<=0)throw std::runtime_error("every layer split must be > 0");sum+=x;}if(sum!=c.layers)throw std::runtime_error("--layer-split must sum to "+std::to_string(c.layers));for(size_t i=0;i<devices.size();i++)for(size_t j=0;j<i;j++)if(devices[i]==devices[j])throw std::runtime_error("--devices must contain distinct GPU indices");m.ctx=std::min(ctx,c.max_ctx);if(m.ctx<128)throw std::runtime_error("context too small");fprintf(stderr,"GPT-OSS GGUF: L=%d E=%d topk=%d hidden=%d vocab=%d ctx=%d\n",c.layers,c.experts,c.topk,c.hidden,c.vocab,m.ctx);int begin=0;for(size_t i=0;i<devices.size();i++){auto d=std::make_unique<DeviceShard>();d->device_index=devices[i];d->layer_begin=begin;d->layer_end=begin+split[i];d->vk=std::make_unique<VulkanCompute>();d->vk->init(devices[i]);make_pipelines(*d);d->layers.reserve(split[i]);if(i==0){d->embedding=upload_mat(*d->vk,m.gguf.get("token_embd.weight"));validate_matrix(d->embedding,c.vocab,c.hidden,"token_embd.weight");}for(int l=d->layer_begin;l<d->layer_end;l++)load_layer(m,*d,l);if(i+1==devices.size()){d->final_norm=upload_f32_vec(*d->vk,m.gguf.get("output_norm.weight"));d->unembedding=upload_mat(*d->vk,m.gguf.get("output.weight"));validate_matrix(d->unembedding,c.vocab,c.hidden,"output.weight");d->s.logits=d->vk->create_device_buffer((size_t)c.vocab*4);d->s.out_token=d->vk->create_host_buffer(4);}alloc_state(m,*d);m.shards.push_back(std::move(d));begin+=split[i];}fprintf(stderr,"Multi-GPU pipeline:");for(auto& d:m.shards)fprintf(stderr," GPU%d=[%d,%d)",d->device_index,d->layer_begin,d->layer_end);fprintf(stderr,"\n");fprintf(stderr,"Optimized kernels v4: packed-u32 Q4, row-parallel vec4 F32 router, two-pass argmax, last-GPU LM head, %s attention\n",m.ctx<=4096?"tiled-fast":"legacy (>4096 ctx)");}

static uint64_t rng_state=0x123456789abcdefULL;static uint32_t rnd32(){rng_state^=rng_state>>12;rng_state^=rng_state<<25;rng_state^=rng_state>>27;return(uint32_t)((rng_state*0x2545F4914F6CDD1DULL)>>32);}

static void forward(GptModel& m,int token,int pos,bool need_logits,float temperature,TokenProfile* prof=nullptr){
    auto& c=m.c;if(pos>=m.ctx)throw std::runtime_error("context exhausted");const size_t boundary_bytes=(size_t)c.hidden*4;
    auto whole0=std::chrono::steady_clock::now();
    if(prof){prof->pos=pos;prof->gpu.clear();prof->cpu_memcpy_us=0.0;}
    for(size_t si=0;si<m.shards.size();si++){
        auto shard0=std::chrono::steady_clock::now();
        auto& d=*m.shards[si];auto& vk=*d.vk;auto& s=d.s;vk.begin_commands();vk.profile_begin_command(prof!=nullptr);
        auto PB=[&](const std::string& name,VkPipelineStageFlagBits st=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT){return vk.profile_begin_event(name,st);};
        auto PE=[&](int e,VkPipelineStageFlagBits st=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT){vk.profile_end_event(e,st);};
        if(si==0){int e=PB("input_embed");embed(d,d.embedding,token,s.x);barrier(d,{&s.x});PE(e);}
        else{int e=PB("input_upload",VK_PIPELINE_STAGE_TRANSFER_BIT);vk.host_to_transfer_barrier({&s.boundary_in});vk.copy_buffer_recorded(s.boundary_in,s.x,boundary_bytes);vk.transfer_to_compute_barrier({&s.x});PE(e,VK_PIPELINE_STAGE_TRANSFER_BIT);}
        {int e=PB("initial_norm");rms(d,s.norm,s.x,d.layers[0].attn_norm,c.hidden,c.eps);barrier(d,{&s.norm});PE(e);}
        for(size_t li=0;li<d.layers.size();li++){
            int gl=d.layer_begin+(int)li;auto& w=d.layers[li];std::string lp="L"+std::to_string(gl)+"/";
            {int e=PB(lp+"qkv_dense");mv(d,w.q,s.norm,s.qkv,w.q_bias,true,0);mv(d,w.k,s.norm,s.qkv,w.k_bias,true,c.q_heads*c.head_dim);mv(d,w.v,s.norm,s.qkv,w.v_bias,true,c.q_heads*c.head_dim+c.kv_heads*c.head_dim);barrier(d,{&s.qkv});PE(e);}
            {int e=PB(lp+"rope_kv");PCQKVCache qc{pos,m.ctx,(int)li,c.q_heads,c.kv_heads,c.head_dim,c.head_dim/2,0};int tasks=c.q_heads*(c.head_dim/2)+c.kv_heads*(c.head_dim/2)+c.kv_heads*c.head_dim;vk.dispatch(d.p.qkv_cache,{&s.qkv,&s.q,&s.kcache,&s.vcache,&s.rope_cos,&s.rope_sin},&qc,sizeof(qc),(tasks+255)/256,1,1);VkDeviceSize kv_off=(VkDeviceSize)(((size_t)li*m.ctx+(size_t)pos)*c.kv_heads*c.head_dim*4ull),kv_bytes=(VkDeviceSize)((size_t)c.kv_heads*c.head_dim*4ull);VulkanBuffer kc=vk.descriptor_view(s.kcache,kv_off,kv_bytes),vc=vk.descriptor_view(s.vcache,kv_off,kv_bytes);barrier(d,{&s.q,&kc,&vc});PE(e);}
            {int e=PB(lp+"attention");PCA ap{pos,m.ctx,(int)li,c.q_heads,c.kv_heads,c.head_dim,(gl%2==0)?c.sliding:0,1.0f/sqrtf((float)c.head_dim)};auto& attn_p=(m.ctx<=4096)?d.p.attn_fast:d.p.attn_legacy;vk.dispatch(attn_p,{&s.q,&s.kcache,&s.vcache,&w.sinks,&s.attn},&ap,sizeof(ap),c.q_heads,1,1);barrier(d,{&s.attn});PE(e);}
            {int e=PB(lp+"attn_out");mv(d,w.out,s.attn,s.tmp,w.out_bias,true);barrier(d,{&s.tmp});PE(e);}
            {int e=PB(lp+"resid_mlp_norm");add_rms(d,s.x,s.tmp,w.mlp_norm,s.norm,c.hidden,c.eps);barrier(d,{&s.x,&s.norm});PE(e);}
            {int e=PB(lp+"router_topk");
                if(w.gate.kind==MatKind::F32)router_f32(d,w.gate,s.norm,s.router,w.gate_bias);
                else mv(d,w.gate,s.norm,s.router,w.gate_bias,true);
                barrier(d,{&s.router});
                PC4 tk{c.experts,c.topk,0,0};vk.dispatch(d.p.topk,{&s.router,&s.route_ids,&s.route_w},&tk,sizeof(tk),1,1,1);
                barrier(d,{&s.route_ids,&s.route_w});PE(e);
            }
            {int e=PB(lp+"expert_gate_up");PCMXAct e1{c.intermediate,c.hidden,c.hidden/32,c.topk,0,c.intermediate,c.swiglu_limit,1.702f};auto& p1=(w.gate_exp.kind==ExpertKind::Q4)?d.p.q4_swiglu:d.p.mx_swiglu;vk.dispatch(p1,{&s.mlp_act,&s.norm,&w.gate_exp.b,&w.gate_exp.scale,&w.gate_exp_bias,&w.up_exp.b,&w.up_exp.scale,&w.up_exp_bias,&s.route_ids},&e1,sizeof(e1),row_groups(vk,c.intermediate),c.topk,1);barrier(d,{&s.mlp_act});PE(e);}
            {int e=PB(lp+"expert_down");PCMX e2{c.hidden,c.intermediate,c.intermediate/32,c.topk,c.intermediate,c.hidden};auto& p2=(w.down_exp.kind==ExpertKind::Q4)?d.p.q4_reduce:d.p.mx_reduce;vk.dispatch(p2,{&s.mlp_out,&s.mlp_act,&w.down_exp.b,&w.down_exp.scale,&w.down_exp_bias,&s.route_ids,&s.route_w},&e2,sizeof(e2),mx_reduce_groups(vk,c.hidden,c.topk),1,1);barrier(d,{&s.mlp_out});PE(e);}
            {int e=PB(lp+"residual_next_norm");if(li+1<d.layers.size()){add_rms(d,s.x,s.mlp_out,d.layers[li+1].attn_norm,s.norm,c.hidden,c.eps);barrier(d,{&s.x,&s.norm});}else{add(d,s.x,s.mlp_out,c.hidden);barrier(d,{&s.x});}PE(e);}
        }
        if(si+1<m.shards.size()){
            int e=PB("handoff_download",VK_PIPELINE_STAGE_TRANSFER_BIT);vk.compute_to_transfer_barrier(s.x);vk.copy_buffer_recorded(s.x,s.boundary_out,boundary_bytes);vk.transfer_to_host_barrier(s.boundary_out);PE(e,VK_PIPELINE_STAGE_TRANSFER_BIT);vk.end_commands();vk.submit_and_wait();
            if(prof){TokenProfile::GpuSample gs;gs.device=d.device_index;gs.layer_begin=d.layer_begin;gs.layer_end=d.layer_end;gs.events=vk.profile_collect_us();gs.wall_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-shard0).count();prof->gpu.push_back(std::move(gs));}
            auto& next=*m.shards[si+1];auto mc0=std::chrono::steady_clock::now();memcpy(next.s.boundary_in.mapped,s.boundary_out.mapped,boundary_bytes);if(prof)prof->cpu_memcpy_us+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-mc0).count();
        }else{
            if(need_logits){
                {int e=PB("final_norm");rms(d,s.norm,s.x,d.final_norm,c.hidden,c.eps);barrier(d,{&s.norm});PE(e);}
                {int e=PB("lm_head");mv(d,d.unembedding,s.norm,s.logits,s.dummy,false);barrier(d,{&s.logits});PE(e);}
                {int e=PB("sampling");if(temperature==0.0f){
                    const int groups=128;PC4 a1{c.vocab,groups,0,0};
                    vk.dispatch(d.p.argmax_stage1,{&s.logits,&s.argmax_vals,&s.argmax_ids},&a1,sizeof(a1),groups,1,1);
                    barrier(d,{&s.argmax_vals,&s.argmax_ids});
                    PC4 a2{groups,0,0,0};vk.dispatch(d.p.argmax_stage2,{&s.argmax_vals,&s.argmax_ids,&s.out_token},&a2,sizeof(a2),1,1,1);
                }else{PCGumbel sm{c.vocab,1.0f/temperature,rnd32(),0};vk.dispatch(d.p.gumbel,{&s.logits,&s.out_token},&sm,sizeof(sm),1,1,1);}vk.compute_to_host_barrier(s.out_token);PE(e);}
            }
            vk.end_commands();vk.submit_and_wait();
            if(prof){TokenProfile::GpuSample gs;gs.device=d.device_index;gs.layer_begin=d.layer_begin;gs.layer_end=d.layer_end;gs.events=vk.profile_collect_us();gs.wall_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-shard0).count();prof->gpu.push_back(std::move(gs));}
        }
    }
    if(prof)prof->total_wall_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-whole0).count();
}

static void print_token_profile(const TokenProfile& p,bool detail){
    fprintf(stderr,"\n[Profile token %d] pos=%d total wall %.3f ms (%.1f tok/s)\n",p.ordinal,p.pos,p.total_wall_us/1000.0,p.total_wall_us>0?1e6/p.total_wall_us:0.0);
    fprintf(stderr,"  CPU boundary memcpy: %.2f us\n",p.cpu_memcpy_us);
    const char* cats[]={"qkv_dense","rope_kv","attention","attn_out","resid_mlp_norm","router_topk","expert_gate_up","expert_down","residual_next_norm"};
    for(const auto& g:p.gpu){
        int nl=g.layer_end-g.layer_begin;double event_sum=0;for(auto& e:g.events)event_sum+=e.second;
        fprintf(stderr,"  GPU %d layers [%d,%d): wall %.3f ms, timestamped %.3f ms, unaccounted %.3f ms\n",g.device,g.layer_begin,g.layer_end,g.wall_us/1000.0,event_sum/1000.0,(g.wall_us-event_sum)/1000.0);
        std::unordered_map<std::string,double> cat_us;
        for(const char* cat:cats){double us=0;for(auto& e:g.events){auto slash=e.first.find('/');if(slash!=std::string::npos&&e.first.substr(slash+1)==cat)us+=e.second;}cat_us[cat]=us;if(us>0)fprintf(stderr,"    %-20s %8.2f us total  %7.2f us/layer\n",cat,us,nl?us/nl:us);}
        double dense=cat_us["qkv_dense"]+cat_us["attn_out"],moe=cat_us["expert_gate_up"]+cat_us["expert_down"];
        fprintf(stderr,"    %-20s %8.2f us total  %7.2f us/layer\n","DENSE_Q4_COMBINED",dense,nl?dense/nl:dense);
        fprintf(stderr,"    %-20s %8.2f us total  %7.2f us/layer\n","MOE_COMBINED",moe,nl?moe/nl:moe);
        for(auto& e:g.events)if(e.first.find('/')==std::string::npos)fprintf(stderr,"    %-20s %8.2f us\n",e.first.c_str(),e.second);
        if(detail){
            for(int l=g.layer_begin;l<g.layer_end;l++){
                fprintf(stderr,"    L%-2d",l);std::string pre="L"+std::to_string(l)+"/";
                for(const char* cat:cats){double us=0;for(auto& e:g.events)if(e.first==pre+cat){us=e.second;break;}fprintf(stderr," %s=%.1f",cat,us);}fprintf(stderr," us\n");
            }
        }
    }
    fprintf(stderr,"  llama.cpp RX6600 targets/layer: dense-Q4~138 us, MoE~496 us, attention~19 us, whole layer~750 us\n");
}
static int sample_token(GptModel& m){return *(volatile int*)m.shards.back()->s.out_token.mapped;}static void reset_kv(GptModel& m){for(auto& dp:m.shards){dp->vk->clear_buffer(dp->s.kcache);dp->vk->clear_buffer(dp->s.vcache);}}

// -----------------------------------------------------------------------------
// Harmony prompt rendering, chat mode, and OpenAI-compatible HTTP server

struct Turn { std::string user, assistant; };
struct ChatMessage { std::string role, content; };

static std::string date_ymd() {
    time_t tt=time(nullptr); struct tm tm{}; localtime_r(&tt,&tm);
    char b[32]; strftime(b,sizeof(b),"%Y-%m-%d",&tm); return b;
}

static std::string default_system_prompt(const std::string& reasoning) {
    return "You are ChatGPT, a large language model trained by OpenAI.\n"
           "Knowledge cutoff: 2024-06\nCurrent date: "+date_ymd()+
           "\n\nReasoning: "+reasoning+
           "\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.";
}

static std::string harmony_prompt(const std::vector<Turn>& history,
                                  const std::string& user,
                                  const std::string& reasoning) {
    std::string s="<|start|>system<|message|>"+default_system_prompt(reasoning)+"<|end|>";
    for(const auto& t:history) {
        s += "<|start|>user<|message|>"+t.user+"<|end|>";
        s += "<|start|>assistant<|channel|>final<|message|>"+t.assistant+"<|return|>";
    }
    s += "<|start|>user<|message|>"+user+"<|end|><|start|>assistant";
    return s;
}

static std::string harmony_prompt_messages(const std::vector<ChatMessage>& messages,
                                           const std::string& reasoning) {
    std::string system=default_system_prompt(reasoning);
    for(const auto& m:messages) {
        if(m.role=="system" || m.role=="developer") {
            system += "\n\n" + m.content;
        }
    }
    std::string s="<|start|>system<|message|>"+system+"<|end|>";
    for(const auto& m:messages) {
        if(m.role=="system" || m.role=="developer") continue;
        if(m.role=="user") {
            s += "<|start|>user<|message|>"+m.content+"<|end|>";
        } else if(m.role=="assistant") {
            s += "<|start|>assistant<|channel|>final<|message|>"+m.content+"<|return|>";
        } else {
            throw std::runtime_error("unsupported chat role: "+m.role);
        }
    }
    s += "<|start|>assistant";
    return s;
}

static bool tail_eq(const std::vector<int>& a,const std::vector<int>& b) {
    if(a.size()<b.size()) return false;
    size_t q=a.size()-b.size();
    for(size_t i=0;i<b.size();i++) if(a[q+i]!=b[i]) return false;
    return true;
}

struct GenerationResult {
    std::string text;
    int prompt_tokens=0;
    int completion_tokens=0;
    double prefill_seconds=0.0;
    double generation_seconds=0.0;
};

using TextSink = std::function<void(const std::string&)>;

static GenerationResult generate(GptModel& m, HarmonyTokenizer& tok,
                                 const std::string& rendered, int max_new,
                                 float temp, bool raw, bool verbose,
                                 const TextSink& sink = {}) {
    GenerationResult result;
    std::vector<int> ids=tok.encode(rendered);
    if(ids.empty()) throw std::runtime_error("prompt tokenized empty");
    if((int)ids.size()>=m.ctx) throw std::runtime_error("prompt exceeds context");
    result.prompt_tokens=(int)ids.size();

    if(verbose) fprintf(stderr,"[Prefill] %zu tokens\n",ids.size());
    auto t0=std::chrono::steady_clock::now();
    for(size_t i=0;i<ids.size();i++) {
        bool last=i+1==ids.size();
        forward(m,ids[i],(int)i,last,temp);
        if(verbose && ((i+1)%8==0 || last)) {
            fprintf(stderr,"\r[Prefill] %zu/%zu",i+1,ids.size()); fflush(stderr);
        }
    }
    result.prefill_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    if(verbose) fprintf(stderr,"\r[Prefill] %.2fs, %.2f tok/s                \n",
                       result.prefill_seconds,ids.size()/std::max(result.prefill_seconds,1e-9));

    int root=sample_token(m),pos=(int)ids.size();
    int ret=tok.special("<|return|>"),eot=tok.special("<|endoftext|>");
    std::vector<int> final_prefix=tok.encode("<|channel|>final<|message|>"),generated;
    bool in_final=raw;
    std::string final_text;
    auto g0=std::chrono::steady_clock::now();
    int emitted=0;
    if(verbose) fprintf(stderr,"[Generation] started; analysis is hidden until the final channel (use --raw-harmony to display it)\n");

    while(emitted<max_new && pos<m.ctx) {
        if(root==ret || root==eot) break;
        generated.push_back(root);
        if(raw) {
            std::string z=tok.decode_one(root);
            final_text+=z;
            if(sink) sink(z);
        } else if(!in_final) {
            if(tail_eq(generated,final_prefix)) {
                in_final=true;
                generated.resize(generated.size()-final_prefix.size());
            }
        } else {
            std::string z=tok.decode_one(root);
            if(!tok.is_special(root)) {
                final_text+=z;
                if(sink) sink(z);
            }
        }

        TokenProfile tp;TokenProfile* tpp=nullptr;
        if(m.profile && emitted<m.profile_tokens){tp.ordinal=emitted+1;tpp=&tp;}
        forward(m,root,pos,true,temp,tpp);
        if(tpp)print_token_profile(tp,m.profile_detail);
        pos++; root=sample_token(m); emitted++;
        if(verbose && (emitted%8)==0) {
            fprintf(stderr,"\r[Generation progress] %d tokens%s   ",emitted,in_final?" (final)":" (hidden analysis)");
            fflush(stderr);
        }
    }
    if(verbose && emitted>=8) fprintf(stderr,"\n");

    if(!raw && !in_final) {
        // If the model never emitted the final-channel marker within max_new,
        // retain the old CLI behavior and return the generated bytes instead of an empty response.
        final_text=tok.decode(generated);
        if(sink && !final_text.empty()) sink(final_text);
    }
    result.text=final_text;
    result.completion_tokens=emitted;
    result.generation_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-g0).count();
    if(verbose) fprintf(stderr,"[Generation] %d tokens, %.2f tok/s\n",emitted,
                       emitted/std::max(result.generation_seconds,1e-9));
    return result;
}

static std::string run_prompt(GptModel& m,HarmonyTokenizer& tok,const std::string& rendered,
                              int max_new,float temp,bool raw) {
    auto printer=[](const std::string& z){fwrite(z.data(),1,z.size(),stdout);fflush(stdout);};
    GenerationResult r=generate(m,tok,rendered,max_new,temp,raw,true,printer);
    printf("\n"); return r.text;
}

static void warmup_model(GptModel& m,HarmonyTokenizer& tok,int tokens) {
    if(tokens<=0) return;
    std::vector<int> ids=tok.encode("warmup");
    if(ids.empty()) return;
    int id=ids.front();
    reset_kv(m);
    auto t0=std::chrono::steady_clock::now();
    for(int i=0;i<tokens;i++) forward(m,id,i,true,0.0f);
    double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    reset_kv(m);
    fprintf(stderr,"[Warmup] %d token forwards in %.3fs (%.2f tok/s)\n",
            tokens,sec,tokens/std::max(sec,1e-9));
}

// -----------------------------------------------------------------------------
// Small HTTP/1.1 server. One model context is shared, so requests are intentionally
// serialized. This keeps VRAM usage fixed and avoids corrupting the shared KV/state.

struct HttpRequest {
    std::string method,path,body;
    std::unordered_map<std::string,std::string> headers;
};

static std::string lower_ascii(std::string s) {
    for(char& c:s) c=(char)std::tolower((unsigned char)c); return s;
}

static bool send_all(int fd,const char* p,size_t n) {
    while(n) {
        ssize_t r=send(fd,p,n,MSG_NOSIGNAL);
        if(r<0) { if(errno==EINTR) continue; return false; }
        if(r==0) return false;
        p+=r; n-=(size_t)r;
    }
    return true;
}
static bool send_all(int fd,const std::string& s){return send_all(fd,s.data(),s.size());}

static HttpRequest read_http_request(int fd) {
    constexpr size_t MAX_HEADER=64*1024, MAX_BODY=8*1024*1024;
    std::string data; char buf[8192]; size_t header_end=std::string::npos;
    while((header_end=data.find("\r\n\r\n"))==std::string::npos) {
        ssize_t n=recv(fd,buf,sizeof(buf),0);
        if(n<0){if(errno==EINTR)continue;throw std::runtime_error("recv failed");}
        if(n==0) throw std::runtime_error("client closed before headers");
        data.append(buf,(size_t)n);
        if(data.size()>MAX_HEADER) throw std::runtime_error("HTTP headers too large");
    }
    HttpRequest r;
    std::istringstream hs(data.substr(0,header_end));
    std::string line;
    if(!std::getline(hs,line)) throw std::runtime_error("empty HTTP request");
    if(!line.empty()&&line.back()=='\r')line.pop_back();
    {std::istringstream first(line);std::string version;first>>r.method>>r.path>>version;if(r.method.empty()||r.path.empty())throw std::runtime_error("bad HTTP request line");}
    while(std::getline(hs,line)) {
        if(!line.empty()&&line.back()=='\r')line.pop_back();
        size_t c=line.find(':'); if(c==std::string::npos) continue;
        std::string k=lower_ascii(line.substr(0,c)),v=line.substr(c+1);
        while(!v.empty()&&(v.front()==' '||v.front()=='\t'))v.erase(v.begin());
        r.headers[k]=v;
    }
    size_t content_length=0;
    auto it=r.headers.find("content-length");
    if(it!=r.headers.end()) content_length=(size_t)std::stoull(it->second);
    if(content_length>MAX_BODY) throw std::runtime_error("HTTP body too large");
    size_t body0=header_end+4;
    while(data.size()-body0<content_length) {
        ssize_t n=recv(fd,buf,sizeof(buf),0);
        if(n<0){if(errno==EINTR)continue;throw std::runtime_error("recv body failed");}
        if(n==0) throw std::runtime_error("client closed during body");
        data.append(buf,(size_t)n);
    }
    r.body=data.substr(body0,content_length);
    return r;
}

static std::string json_escape(const std::string& s) {
    std::string o; o.reserve(s.size()+16); o.push_back('"');
    static const char* hex="0123456789abcdef";
    for(unsigned char c:s) {
        switch(c) {
            case '"': o+="\\\""; break; case '\\':o+="\\\\";break;
            case '\b':o+="\\b";break;case '\f':o+="\\f";break;
            case '\n':o+="\\n";break;case '\r':o+="\\r";break;case '\t':o+="\\t";break;
            default:
                if(c<0x20){o+="\\u00";o.push_back(hex[c>>4]);o.push_back(hex[c&15]);}
                else o.push_back((char)c);
        }
    }
    o.push_back('"'); return o;
}

static void http_reply(int fd,int status,const char* reason,const std::string& body,
                       const char* content_type="application/json") {
    std::ostringstream h;
    h<<"HTTP/1.1 "<<status<<" "<<reason<<"\r\n"
     <<"Content-Type: "<<content_type<<"\r\n"
     <<"Content-Length: "<<body.size()<<"\r\n"
     <<"Connection: close\r\n"
     <<"Access-Control-Allow-Origin: *\r\n"
     <<"Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
     <<"Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\r\n";
    send_all(fd,h.str()); send_all(fd,body);
}

static std::string content_from_json(const JValue& c) {
    if(c.type==JValue::STRING) return c.str;
    if(c.type==JValue::ARRAY) {
        std::string out;
        for(const JValue& part:c.arr) {
            if(part.type!=JValue::OBJECT) continue;
            const JValue* type=part.find("type");
            const JValue* text=part.find("text");
            if(type && text && type->type==JValue::STRING && text->type==JValue::STRING &&
               (type->str=="text" || type->str=="input_text")) out+=text->str;
        }
        return out;
    }
    throw std::runtime_error("message content must be a string or text-content array");
}

static std::vector<ChatMessage> parse_chat_messages(const JValue& root) {
    const JValue* messages=root.find("messages");
    if(!messages || messages->type!=JValue::ARRAY || messages->arr.empty())
        throw std::runtime_error("messages must be a non-empty array");
    std::vector<ChatMessage> out; out.reserve(messages->arr.size());
    for(const JValue& v:messages->arr) {
        if(v.type!=JValue::OBJECT) throw std::runtime_error("each message must be an object");
        const JValue* role=v.find("role"),*content=v.find("content");
        if(!role||role->type!=JValue::STRING||!content) throw std::runtime_error("each message needs role and content");
        out.push_back({role->str,content_from_json(*content)});
    }
    return out;
}

static std::string make_request_id() {
    static uint64_t seq=0;
    return "chatcmpl-vk-"+std::to_string((unsigned long long)time(nullptr))+"-"+std::to_string(++seq);
}

static void handle_chat_completion(int fd,GptModel& m,HarmonyTokenizer& tok,
                                   const HttpRequest& req,const std::string& default_reasoning,
                                   int default_max_new,float default_temp) {
    JValue root=JsonParser(req.body.data(),req.body.size()).parse();
    if(root.type!=JValue::OBJECT) throw std::runtime_error("request JSON must be an object");
    auto messages=parse_chat_messages(root);
    int max_new=default_max_new;
    float temp=default_temp;
    bool stream=false;
    std::string reasoning=default_reasoning;
    if(const JValue* x=root.find("max_tokens")) max_new=x->as_int();
    if(const JValue* x=root.find("max_completion_tokens")) max_new=x->as_int();
    if(const JValue* x=root.find("temperature")) temp=(float)x->as_num();
    if(const JValue* x=root.find("stream")) stream=x->type==JValue::BOOL && x->b;
    if(const JValue* x=root.find("reasoning_effort")) if(x->type==JValue::STRING) reasoning=x->str;
    if(max_new<=0 || temp<0) throw std::runtime_error("invalid generation options");
    if(reasoning!="low"&&reasoning!="medium"&&reasoning!="high") reasoning=default_reasoning;

    reset_kv(m);
    auto started=std::chrono::steady_clock::now();
    GenerationResult g=generate(m,tok,harmony_prompt_messages(messages,reasoning),max_new,temp,false,true,{});
    double total=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    std::string id=make_request_id();
    long long created=(long long)time(nullptr);

    if(stream) {
        // Buffered SSE for broad OpenAI-client compatibility. Generation is complete before
        // the first event is sent, so this does not yet provide token-by-token latency.
        std::ostringstream h;
        h<<"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
        send_all(fd,h.str());
        std::string chunk="data: {\"id\":"+json_escape(id)+",\"object\":\"chat.completion.chunk\",\"created\":"+std::to_string(created)+",\"model\":\"gpt-oss-vulkan\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":"+json_escape(g.text)+"},\"finish_reason\":\"stop\"}]}\n\n";
        send_all(fd,chunk);send_all(fd,"data: [DONE]\n\n");
    } else {
        std::ostringstream body;
        body<<"{\"id\":"<<json_escape(id)
            <<",\"object\":\"chat.completion\",\"created\":"<<created
            <<",\"model\":\"gpt-oss-vulkan\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"
            <<json_escape(g.text)<<"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":"<<g.prompt_tokens
            <<",\"completion_tokens\":"<<g.completion_tokens<<",\"total_tokens\":"<<(g.prompt_tokens+g.completion_tokens)
            <<"},\"x_gptoss_vulkan\":{\"prefill_seconds\":"<<g.prefill_seconds
            <<",\"generation_seconds\":"<<g.generation_seconds<<",\"request_seconds\":"<<total
            <<",\"decode_tokens_per_second\":"<<(g.completion_tokens/std::max(g.generation_seconds,1e-9))<<"}}";
        http_reply(fd,200,"OK",body.str());
    }
}

static void run_server(GptModel& m,HarmonyTokenizer& tok,const std::string& host,int port,
                       const std::string& reasoning,int max_new,float temp) {
    signal(SIGPIPE,SIG_IGN);
    int sfd=socket(AF_INET,SOCK_STREAM,0);
    if(sfd<0) throw std::runtime_error("socket failed");
    int one=1;setsockopt(sfd,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one));
    sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons((uint16_t)port);
    if(host=="0.0.0.0"||host=="*") addr.sin_addr.s_addr=INADDR_ANY;
    else if(host=="127.0.0.1"||host=="localhost") addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    else if(inet_pton(AF_INET,host.c_str(),&addr.sin_addr)!=1){close(sfd);throw std::runtime_error("--host currently accepts an IPv4 address, localhost, or 0.0.0.0");}
    if(bind(sfd,(sockaddr*)&addr,sizeof(addr))<0){int e=errno;close(sfd);throw std::runtime_error("bind failed: "+std::string(strerror(e)));}
    if(listen(sfd,16)<0){int e=errno;close(sfd);throw std::runtime_error("listen failed: "+std::string(strerror(e)));}
    fprintf(stderr,"[Server] listening on http://%s:%d\n",host.c_str(),port);
    fprintf(stderr,"[Server] OpenAI endpoint: POST /v1/chat/completions (requests serialized)\n");

    for(;;) {
        sockaddr_in peer{};socklen_t plen=sizeof(peer);int fd=accept(sfd,(sockaddr*)&peer,&plen);
        if(fd<0){if(errno==EINTR)continue;int e=errno;close(sfd);throw std::runtime_error("accept failed: "+std::string(strerror(e)));}
        try {
            HttpRequest req=read_http_request(fd);
            if(req.method=="OPTIONS") {
                http_reply(fd,204,"No Content","");
            } else if(req.method=="GET" && (req.path=="/health"||req.path=="/v1/health")) {
                http_reply(fd,200,"OK","{\"status\":\"ok\"}");
            } else if(req.method=="GET" && req.path=="/v1/models") {
                http_reply(fd,200,"OK","{\"object\":\"list\",\"data\":[{\"id\":\"gpt-oss-vulkan\",\"object\":\"model\",\"owned_by\":\"local\"}]}");
            } else if(req.method=="POST" && (req.path=="/v1/chat/completions"||req.path=="/chat/completions")) {
                handle_chat_completion(fd,m,tok,req,reasoning,max_new,temp);
            } else {
                http_reply(fd,404,"Not Found","{\"error\":{\"message\":\"not found\"}}");
            }
        } catch(const std::exception& e) {
            fprintf(stderr,"[Server] request error: %s\n",e.what());
            std::string body="{\"error\":{\"message\":"+json_escape(e.what())+"}}";
            http_reply(fd,400,"Bad Request",body);
        }
        close(fd);
    }
}

static void run_chat_mode(GptModel& m,HarmonyTokenizer& tok,const std::string& reasoning,
                          int max_new,float temp,bool raw) {
    std::vector<Turn> hist;std::string line;
    fprintf(stderr,"[Chat] commands: /reset, /history, /exit\n");
    for(;;) {
        printf("\nUser: ");fflush(stdout);
        if(!std::getline(std::cin,line))break;
        if(line=="/exit"||line=="/quit")break;
        if(line=="/reset"){hist.clear();reset_kv(m);printf("history cleared\n");continue;}
        if(line=="/history"){printf("%zu completed turns\n",hist.size());continue;}
        if(line.empty())continue;
        reset_kv(m);
        std::string rendered=harmony_prompt(hist,line,reasoning);
        printf("Assistant: ");fflush(stdout);
        std::string ans=run_prompt(m,tok,rendered,max_new,temp,raw);
        if(!raw)hist.push_back({line,ans});
    }
}

static void usage(const char* a) {
    fprintf(stderr,
      "Usage: %s -m MODEL.gguf [MODE] [options]\n"
      "Modes:\n"
      "  -p, --prompt TEXT          one-shot prompt\n"
      "  -i, --interactive, --chat interactive chat with history\n"
      "  --server                   OpenAI-compatible HTTP server\n"
      "Server options:\n"
      "  --host 127.0.0.1           bind IPv4 address\n"
      "  --port 8080                listen port\n"
      "Common options:\n"
      "  -c, --ctx 4096             context length\n"
      "  -n, --max-new 512         maximum generated tokens\n"
      "  -t, --temperature 0.7     sampling temperature\n"
      "  --devices 0,1,2           Vulkan devices\n"
      "  --layer-split 8,8,8       layers per device\n"
      "  --reasoning low|medium|high\n"
      "  --warmup N                 warm-up token forwards (default 4)\n"
      "  --no-warmup                disable warm-up\n"
      "  --profile                  timestamp first generated tokens\n"
      "  --profile-tokens N         generated forwards to profile (default 4)\n"
      "  --profile-detail           also print every layer instead of only aggregates\n"
      "  --tokenizer tokenizer.json optional tokenizer override\n"
      "  --raw-harmony              show raw Harmony output in CLI/chat\n",a);
}

int main(int argc,char**argv){try{
    std::string model,prompt,tokenizer_path,reasoning="medium",devices_s="0,1,2",split_s,host="127.0.0.1";
    int ctx=4096,max_new=512,port=8080,warmup=4,profile_tokens=4;
    float temp=0.7f;
    bool interactive=false,server=false,raw=false,profile=false,profile_detail=false;
    for(int i=1;i<argc;i++){
        std::string a=argv[i];
        auto need=[&](){if(i+1>=argc)throw std::runtime_error("missing value after "+a);return std::string(argv[++i]);};
        if(a=="-m"||a=="--model")model=need();
        else if(a=="-p"||a=="--prompt")prompt=need();
        else if(a=="-i"||a=="--interactive"||a=="--chat")interactive=true;
        else if(a=="--server")server=true;
        else if(a=="--host")host=need();
        else if(a=="--port")port=std::stoi(need());
        else if(a=="--warmup")warmup=std::stoi(need());
        else if(a=="--no-warmup")warmup=0;
        else if(a=="--profile")profile=true;
        else if(a=="--profile-tokens")profile_tokens=std::stoi(need());
        else if(a=="--profile-detail"){profile=true;profile_detail=true;}
        else if(a=="-c"||a=="--ctx")ctx=std::stoi(need());
        else if(a=="-n"||a=="--max-new")max_new=std::stoi(need());
        else if(a=="-t"||a=="--temperature")temp=std::stof(need());
        else if(a=="--tokenizer")tokenizer_path=need();
        else if(a=="--reasoning")reasoning=need();
        else if(a=="--raw-harmony")raw=true;
        else if(a=="--devices")devices_s=need();
        else if(a=="--layer-split")split_s=need();
        else if(a=="--device")devices_s=need();
        else if(a=="-h"||a=="--help"){usage(argv[0]);return 0;}
        else throw std::runtime_error("unknown argument: "+a);
    }
    if(model.empty()){usage(argv[0]);return 2;}
    if(interactive&&server)throw std::runtime_error("choose --chat or --server, not both");
    if(reasoning!="low"&&reasoning!="medium"&&reasoning!="high")throw std::runtime_error("--reasoning must be low, medium, or high");
    if(ctx<=0||max_new<=0||temp<0||port<=0||port>65535||warmup<0||profile_tokens<=0)throw std::runtime_error("invalid numeric option");

    fs::path mp=model;HarmonyTokenizer tok;GptModel m;m.gguf.load(mp);
    if(!tokenizer_path.empty()){fprintf(stderr,"Loading tokenizer override %s\n",tokenizer_path.c_str());tok.load(tokenizer_path);}
    else tok.load_gguf(m.gguf);
    auto devices=parse_csv_ints(devices_s,"--devices");
    std::vector<int> split=split_s.empty()?std::vector<int>{}:parse_csv_ints(split_s,"--layer-split");
    load_model(m,mp,devices,split,ctx);
    m.profile=profile;m.profile_detail=profile_detail;m.profile_tokens=profile_tokens;
    if(profile)fprintf(stderr,"Profiler: Vulkan timestamps enabled for first %d generated forwards%s\n",profile_tokens,profile_detail?" (per-layer detail)":"");
    fprintf(stderr,"Ready: context=%d, temperature=%.3f, reasoning=%s, GPUs=%zu\n",m.ctx,temp,reasoning.c_str(),m.shards.size());
    warmup_model(m,tok,warmup);

    if(server) {
        run_server(m,tok,host,port,reasoning,max_new,temp);
    } else if(interactive) {
        run_chat_mode(m,tok,reasoning,max_new,temp,raw);
    } else {
        if(prompt.empty()){std::ostringstream ss;ss<<std::cin.rdbuf();prompt=ss.str();}
        if(prompt.empty())throw std::runtime_error("no prompt supplied (use -p, --chat, or --server)");
        reset_kv(m);run_prompt(m,tok,harmony_prompt({},prompt,reasoning),max_new,temp,raw);
    }
    return 0;
}catch(const std::exception& e){fprintf(stderr,"fatal: %s\n",e.what());return 1;}}
