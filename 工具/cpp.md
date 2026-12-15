# 析构函数

作用：在对象被销毁时自动调用，做“收尾工作”
调用时机：
局部对象离开作用域
delete 动态分配的对象
程序结束时销毁全局/静态对象
```cpp
class Person {
public:
    Person() {
        std::cout << "构造函数\n";
    }

    ~Person() {
        std::cout << "析构函数\n";
    }
};

int main() {
    Person p;
    return 0;
}
```
