package com.example.neuralnetwork.config;

import com.example.neuralnetwork.aop.LoggingAspect;
import com.example.neuralnetwork.aop.SecurityAspect;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.context.annotation.EnableAspectJAutoProxy;

/**
 * Infrastructure Spring AOP partagee, <b>sans Spring Boot</b>.
 *
 * <p>{@link EnableAspectJAutoProxy} enregistre le createur de proxies
 * automatiques qui applique les aspects annotes {@code @Aspect} aux beans.
 * Cette configuration ne definit aucun reseau : elle est importee par les
 * configurations de test ({@link AopConfig}) et de demonstration
 * ({@link DemoConfig}).
 */
@Configuration
@EnableAspectJAutoProxy
public class AspectsConfig {

    @Bean
    public LoggingAspect loggingAspect() {
        return new LoggingAspect();
    }

    @Bean
    public SecurityAspect securityAspect() {
        return new SecurityAspect();
    }
}
