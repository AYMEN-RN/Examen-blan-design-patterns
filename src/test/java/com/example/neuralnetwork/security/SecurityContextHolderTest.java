package com.example.neuralnetwork.security;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

/**
 * {@link SecurityContextHolder} : ThreadLocal, clear, helpers avec try/finally,
 * isolation entre threads et absence de fuite.
 */
class SecurityContextHolderTest {

    @BeforeEach
    void clearBefore() {
        SecurityContextHolder.clear();
    }

    @AfterEach
    void clearAfter() {
        SecurityContextHolder.clear();
    }

    private static SecurityContext context(String username, String... roles) {
        return new SecurityContext(username, List.of(roles));
    }

    @Test
    void setAndGetContext() {
        SecurityContext context = context("alice", "ADMIN");

        SecurityContextHolder.setContext(context);

        assertTrue(SecurityContextHolder.isAuthenticated());
        assertSame(context, SecurityContextHolder.getContext().orElseThrow());
    }

    @Test
    void clearRemovesContext() {
        SecurityContextHolder.setContext(context("alice", "ADMIN"));

        SecurityContextHolder.clear();

        assertFalse(SecurityContextHolder.isAuthenticated());
        assertTrue(SecurityContextHolder.getContext().isEmpty());
    }

    @Test
    void callAsInstallsAndClearsContext() {
        SecurityContextHolder.callAs(context("alice", "ADMIN"), () -> {
            assertEquals("alice", SecurityContextHolder.getContext().orElseThrow().username());
            return null;
        });

        assertTrue(SecurityContextHolder.getContext().isEmpty(),
                "le contexte temporaire doit etre supprime apres callAs");
    }

    @Test
    void callAsRestoresPreviousContext() {
        SecurityContext previous = context("previous", "USER");
        SecurityContextHolder.setContext(previous);

        SecurityContextHolder.callAs(context("temporary", "ADMIN"), () -> {
            assertEquals("temporary", SecurityContextHolder.getContext().orElseThrow().username());
            return null;
        });

        assertSame(previous, SecurityContextHolder.getContext().orElseThrow(),
                "le contexte precedent doit etre restaure");
        assertEquals(Set.of("USER"), SecurityContextHolder.getContext().orElseThrow().roles());
    }

    @Test
    void callAsClearsContextEvenOnException() {
        assertThrows(IllegalStateException.class, () -> SecurityContextHolder.callAs(
                context("alice", "ADMIN"),
                () -> {
                    throw new IllegalStateException("boom");
                }));

        assertTrue(SecurityContextHolder.getContext().isEmpty(),
                "le finally doit nettoyer le contexte malgre l'exception");
    }

    @Test
    void runAsInstallsAndClearsContext() {
        AtomicBoolean executed = new AtomicBoolean(false);

        SecurityContextHolder.runAs(context("runner", "ADMIN"), () -> {
            executed.set(true);
            assertEquals("runner", SecurityContextHolder.getContext().orElseThrow().username());
        });

        assertTrue(executed.get());
        assertTrue(SecurityContextHolder.getContext().isEmpty());
    }

    @Test
    void threadLocalIsNotSharedBetweenThreads() throws Exception {
        SecurityContextHolder.setContext(context("main", "ADMIN"));
        AtomicReference<Boolean> otherThreadSawContext = new AtomicReference<>();

        Thread thread = new Thread(() ->
                otherThreadSawContext.set(SecurityContextHolder.getContext().isPresent()));
        thread.start();
        thread.join();

        assertFalse(otherThreadSawContext.get(), "le ThreadLocal ne doit pas fuiter vers un autre thread");
        assertTrue(SecurityContextHolder.getContext().isPresent(), "le contexte du thread principal reste intact");
    }
}
