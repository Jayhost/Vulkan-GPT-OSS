# Vulkan-GPT-OSS
This is a small Vulkan inference engine for the GPT OSS architecture. 

Make for using custom gpt-oss models.

The original weights can be run using 
gptoss_vulkan_mxfp4.cpp 
g++ -O3 -DNDEBUG -std=c++17 gptoss_vulkan_mxfp4.cpp -o gptoss_vk \
//       $(pkg-config --cflags --libs vulkan shaderc libpcre2-8)
