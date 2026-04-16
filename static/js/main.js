/* GLOBAL JS LOGIC FOR COLLISIONGUARD OS */

document.addEventListener('DOMContentLoaded', () => {
    // Mobile Sidebar Toggle
    const sidebar = document.getElementById('mainSidebar');
    const toggle = document.getElementById('sidebarToggle');
    const close = document.getElementById('sidebarClose');
    const overlay = document.getElementById('sidebarOverlay');

    if (toggle && sidebar) {
        toggle.onclick = () => sidebar.classList.add('open');
    }

    if (close && sidebar) {
        close.onclick = () => sidebar.classList.remove('open');
    }

    if (overlay && sidebar) {
        overlay.onclick = () => sidebar.classList.remove('open');
    }
    
    // Live Clock if exists
    const clock = document.getElementById('liveClock');
    if (clock) {
        setInterval(() => {
            const now = new Date();
            clock.innerText = now.toUTCString().split(' ')[4] + ' UTC';
        }, 1000);
    }
});
