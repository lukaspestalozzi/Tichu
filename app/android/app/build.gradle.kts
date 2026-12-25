plugins {
    id("com.android.application")
    // The Flutter Gradle Plugin must be applied after the Android and Kotlin Gradle plugins.
    id("dev.flutter.flutter-gradle-plugin")
}

android {
    namespace = "dev.tichu.tichu_app"
    compileSdk = flutter.compileSdkVersion
    ndkVersion = flutter.ndkVersion

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    defaultConfig {
        // E04-REQ-23: Q keeps this app id (2026-12-24). A store wants an id
        // that is unique there and can never change it.
        applicationId = "dev.tichu.tichu_app"
        // You can update the following values to match your application needs.
        // For more information, see: https://flutter.dev/to/review-gradle-config.
        minSdk = flutter.minSdkVersion
        targetSdk = flutter.targetSdkVersion
        // Uses the version code from pubspec.yaml. When using split APKs, 1000 * ABI_VERSION
        // is added automatically by Flutter. (https://developer.android.com/studio/build/configure-apk-splits#configure-APK-versions)
        // You can force using the value of versionCode by specifying the `-P force-version-code-ignoring-abi=true`
        // flag during build.
        versionCode = flutter.versionCode
        versionName = flutter.versionName
    }

    signingConfigs {
        // E04-REQ-21: one key for every release build, so that the APK of a
        // later build installs over an earlier one and the phone keeps the
        // saved match, the settings and the player. The key file and its
        // password are public on purpose (Q, 2026-12-24): the app goes from
        // hand to hand among friends. The key proves nothing about who built
        // an APK. A store release needs another key, kept secret.
        create("sideload") {
            storeFile = file("sideload.jks")
            storePassword = "tichu-sideload"
            keyAlias = "sideload"
            keyPassword = "tichu-sideload"
        }
    }

    buildTypes {
        release {
            signingConfig = signingConfigs.getByName("sideload")
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
    }
}

flutter {
    source = "../.."
}
